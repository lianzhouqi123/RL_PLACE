import os
import sys
import time

import numpy as np
import rclpy

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)
WORKSPACE_ROOT = os.path.dirname(PROJECT_ROOT)
get_data_path = os.path.join(WORKSPACE_ROOT, "rm75_act", "src", "useforRL")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if get_data_path not in sys.path:
    sys.path.insert(0, get_data_path)

from developsuit.DRL_utils import TCNActorDeployer
from developsuit.env import RLEnv


ACTOR_PATH = "/home/rm/Documents/peg_in_hole_rl_ywz-main/result/warp_train_fc/104/actor_best.pth"
POLICY_DEVICE = "cpu"
IF_CHANGE_K = False

ENV_CONFIG = {
    # 导纳控制周期。后台柔顺控制线程按这个周期积分控制器状态。
    "admittance_dt": 0.01,
    # RL / 策略决策周期。这里每隔 50ms 执行一次策略与 step。
    "rl_dt": 0.05,
    # 导纳控制器参数。这里直接复用接触 demo 的初始参数。
    "admittance_controller": {
        "md": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
        "dd": [300.0, 300.0, 300.0, 350.0, 350.0, 350.0],
        "kd": [100.0, 100.0, 100.0, 80.0, 80.0, 80.0],
        "max_translational_error_m": 0.2,
        "max_rotational_error_rad": 0.15,
        "max_translational_speed_mps": 0.05,
        "max_rotational_speed_radps": 0.2,
    },
    # TCN 历史窗口长度。
    "history_len": 5,
    # 单帧观测中的运动学维度。
    "kin_obs_dim": 12,
    # 单帧观测中的力觉维度。
    "force_obs_dim": 6,
    # 动作维度。前 6 维为速度，后 6 维为导纳刚度 Kd。
    "action_dim": 12,
    # 虎钳在 world 系下的位姿，格式为 [x, y, z, qw, qx, qy, qz]。
    "vise_pose_w": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    # 这里让 dry-run 只看速度动作，不根据动作修改刚度。
    "if_change_k_by_action": False,
    # 仍保持 dry-run，不真正执行 RL servo。
    "step_dry_run_no_servo": True,
    "step_dry_run_print_action": True,
    "command_block": True,
    "command_trajectory_connect": 0,
    "command_follow": True,
    "command_expand": 0.0,
    "wrench_filter_period_sec": 0.005,
    "wrench_filter_cutoff_hz": 10.0,
    "bias_estimation_duration_sec": 1.0,
    "bias_estimation_interval_sec": 0.01,
    "base_pose": np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, -0.70710678, 0.70710678],
        dtype=float,
    ),
}

# 探测点相对当前 EEF 位姿的平移偏移，单位 m，表达在 world 系下。
# 建议一开始只用毫米级的小幅点动，先看模型输出是否连续、稳定。
PROBE_TRANSLATION_OFFSETS_W = [
    [0.0000, 0.0000, 0.0000],
    [0.0020, 0.0000, 0.0000],
    [-0.0020, 0.0000, 0.0000],
    [0.0000, 0.0020, 0.0000],
    [0.0000, -0.0020, 0.0000],
    [0.0000, 0.0000, 0.0020],
    [0.0000, 0.0000, -0.0020],
]

# blocking 点动的速度。这里故意设小一点，便于安全观察。
PROBE_MOVE_SPEED = 5

# 每次点动结束后，稍微等待滤波和状态读数稳定。
PROBE_SETTLE_SEC = 0.20

# 探测结束后是否回到起始位姿。
RETURN_TO_START = True


def format_array(values, precision=4):
    values = np.asarray(values, dtype=float)
    return np.array2string(
        values,
        precision=precision,
        suppress_small=False,
        separator=", ",
    )


def build_policy_from_env(env, actor_path):
    action_min, action_max = env.action_range
    return TCNActorDeployer(
        kin_dim=env.kin_obs_dim,
        force_dim=env.force_obs_dim,
        action_dim=env.action_dim,
        history_len=env.history_len,
        action_min=action_min,
        action_max=action_max,
        actor_path=actor_path,
        device=POLICY_DEVICE,
        deterministic=True,
    )


def build_target_pose_from_delta(start_pose_w, delta_xyz_w):
    target_pose_w = np.asarray(start_pose_w, dtype=np.float64).copy()
    target_pose_w[:3] += np.asarray(delta_xyz_w, dtype=np.float64).reshape(3)
    return target_pose_w


def print_probe_result(env, action_info, step_info):
    current_eef_pose_w, _ = env.get_eef_pose_world_state()
    current_frame = env.get_observation(flatten=False)[-1]

    print("当前 EEF 位姿（world, [x, y, z, qw, qx, qy, qz]）")
    print(format_array(current_eef_pose_w, precision=5))

    print("当前单帧观测（pos_err_local(3) + ori_err_local(3) + twist_local(6) + wrench_local(6)）")
    print(format_array(current_frame, precision=5))

    print("策略输出")
    print(f"raw_action   = {format_array(action_info['raw_action'], precision=5)}")
    print(f"velocity_cmd = {format_array(action_info['velocity_cmd'], precision=5)}")
    print(f"k_target     = {format_array(action_info['k_target'], precision=5)}")
    if action_info["aux_action"].size > 0:
        print(f"aux_action   = {format_array(action_info['aux_action'], precision=5)}")

    print("env.step(dry-run) 解析结果")
    print(f"velocity_cmd     = {format_array(step_info['velocity_cmd'], precision=5)}")
    print(f"k_target         = {format_array(step_info['k_target'], precision=5)}")
    print(f"k_applied_final  = {format_array(step_info['k_applied_final'], precision=5)}")
    print(f"wrench_world     = {format_array(step_info['wrench_world'], precision=5)}")


def main():
    print(
        "当前脚本为：\n"
        "当前位置附近的策略输出探测。\n"
        "它会先保持 `env.step()` 为 dry-run，不让 RL servo 真正运动；\n"
        "但会通过 blocking 的 EEF 世界系点位移动，让机械臂在当前位置附近做毫米级点动，\n"
        "并在每个探测点打印观测和策略输出。"
    )
    print(
        "\n安全提醒：\n"
        "1. 这不是纯软件 dry-run，因为会执行小范围真实位姿移动。\n"
        "2. 请先确认周围无碰撞风险，并把偏移量保持在很小范围。\n"
        "3. 建议先从 1~2 mm 量级开始。"
    )

    user_input = input("\n是否确认启动附近点动探测？[y/N]: ").strip().lower()
    if user_input not in {"y", "yes"}:
        raise RuntimeError("Demo cancelled by user.")

    env = None
    try:
        env = RLEnv(get_data_path, config=ENV_CONFIG)
        env.reset(
            reset_joint_pose=False,
            reset_gripper=False,
            capture_wrench_bias=True,
        )
        policy = build_policy_from_env(env, ACTOR_PATH)

        start_pose_w, _ = env.get_eef_pose_world_state()
        print("\n起始 EEF 位姿（world）")
        print(format_array(start_pose_w, precision=5))
        print(f"wrench_bias_tcp = {format_array(env.wrench_bias_tcp, precision=5)}")

        for probe_idx, delta_xyz_w in enumerate(PROBE_TRANSLATION_OFFSETS_W, start=1):
            target_pose_w = build_target_pose_from_delta(start_pose_w, delta_xyz_w)

            print(
                f"\n[Probe {probe_idx}/{len(PROBE_TRANSLATION_OFFSETS_W)}] "
                f"delta_xyz_w = {format_array(delta_xyz_w, precision=5)}"
            )
            print(
                "目标 EEF 位姿（world, [x, y, z, qw, qx, qy, qz]）\n"
                f"{format_array(target_pose_w, precision=5)}"
            )

            env.move_arm_to_eef_pose_world(
                target_pose_w,
                speed=PROBE_MOVE_SPEED,
                block=True,
                trajectory_connect=0,
            )
            time.sleep(PROBE_SETTLE_SEC)

            # 点到新位置后，把历史窗口刷新为当前位置对应的真实观测，
            # 避免策略输入混入上一个探测点的旧历史。
            obs = env.refresh_observation_history(flatten=True)

            action_info = policy.act(obs, return_info=True)
            _, _, _, step_info = env.step(
                action_info["raw_action"],
                if_change_k=IF_CHANGE_K,
            )

            print_probe_result(env, action_info, step_info)

        if RETURN_TO_START:
            print("\n探测结束，回到起始位姿。")
            env.move_arm_to_eef_pose_world(
                start_pose_w,
                speed=PROBE_MOVE_SPEED,
                block=True,
                trajectory_connect=0,
            )

        print(
            "\n附近点动探测完成。\n"
            "如果你想更系统地看模型局部响应，下一步可以把这些结果保存成 CSV，"
            "例如记录 `delta_xyz_w / obs / velocity_cmd / k_target`。"
        )
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
