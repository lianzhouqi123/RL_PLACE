import os
import sys

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)
WORKSPACE_ROOT = os.path.dirname(PROJECT_ROOT)
get_data_path = os.path.join(WORKSPACE_ROOT, "rm75_act", "src", "useforRL")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if get_data_path not in sys.path:
    sys.path.insert(0, get_data_path)

import rclpy
import time
import numpy as np
from developsuit.env import BaseEnv

POS_RDM_RANGE = np.array(
    [
        [-0.04, 0.04],
        [-0.04, 0.04],
        [0.04, 0.06],
        [3 / 180 * np.pi, 5 / 180 * np.pi],
    ],
    dtype=float,
)


# `BaseEnv` 的初始化配置集中放在模块顶部，便于统一调参和复用。
ENV_CONFIG = {
    # 后台六维力低通滤波线程的更新周期。
    "wrench_filter_period_sec": 0.005,
    # 六维力低通滤波截止频率；越小越平滑，越大响应越快。
    "wrench_filter_cutoff_hz": 10.0,
    # world/base 坐标变换使用的 base 位姿。
    "base_pose": np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, -0.70710678, 0.70710678],
        dtype=float,
    ),
}


def _normalize_quat_wxyz(quat):
    quat = np.asarray(quat, dtype=float).reshape(4)
    quat_norm = float(np.linalg.norm(quat))
    if np.isclose(quat_norm, 0.0):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    quat = quat / quat_norm
    if quat[0] < 0.0:
        quat = -quat
    return quat


def _quat_multiply_wxyz(q1, q2):
    q1 = np.asarray(q1, dtype=float).reshape(4)
    q2 = np.asarray(q2, dtype=float).reshape(4)
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def _sample_weighted_cone_tilt(angle_range_rad):
    angle_range_rad = np.asarray(angle_range_rad, dtype=float).reshape(2)
    low_max = float(angle_range_rad[0])
    high_max = float(angle_range_rad[1])

    if high_max <= low_max:
        return float(np.random.uniform(0.0, max(low_max, 0.0)))

    low_span = max(low_max, 0.0)
    high_span = high_max - low_max
    total_weight = low_span + 2.0 * high_span
    if total_weight <= 1e-12:
        return 0.0

    selector = float(np.random.uniform(0.0, total_weight))
    if selector < low_span:
        return float(np.random.uniform(0.0, low_max))
    return float(np.random.uniform(low_max, high_max))


def main():
    print(f"当前demo为：\n"
          "移动物块到虎钳上方，准备进行RL策略测试\n"
          "请确认物块与虎钳放置合理，机器人摆放合理，人员离开左臂工作空间"
          )

    user_input = input("\n是否确认启动demo？[y/N]: ").strip().lower()
    if user_input not in {"y", "yes"}:
        raise RuntimeError("Demo cancelled by user.")
    env = BaseEnv(get_data_path, config=ENV_CONFIG)

    # env.reset(reset_joint_pose=False, reset_gripper=False)
    # env.reset(target_pose_b=np.array([0.1, 0.4, 0.4, 0.5, 0.5, 0.5, 0.5]))

    user_input = input(
        "\n是否需要重新夹取物块，如果需要，则请在摆放好物块后输入1；"
        "如果无需夹取，则将初始化到虎钳上方，输入2；"
        "如果需要直接进入随机化 pre-RL 模式，输入3 [1/2/3]: "
    ).strip().lower()
    use_randomized_pre_rl = False
    if user_input in {"1"}:
        env.reset(target_joint_6d=np.array([0, -1.2, 1.2, 0, 1.4, np.pi/2]))

        target_eef_pose_w = np.array([-0.019, -0.5, -0.1, 0, -0.7071068, 0, 0.7071068])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        target_eef_pose_w = np.array([-0.119, -0.4, -0.35, 0, -0.7071068, 0, 0.7071068])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        target_eef_pose_w = np.array([-0.119, -0.4, -0.4, 0, -0.7071068, 0, 0.7071068])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)
        
        env.move_gripper(0.5)
        time.sleep(1)

        target_eef_pose_w = np.array([-0.119, -0.4, -0.35, 0, -0.7071068, 0, 0.7071068])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        target_eef_pose_w = np.array([-0.019, -0.5, -0.1, 0, -0.7071068, 0, 0.7071068])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)
        
    elif user_input in {"2"}:
        env.reset(reset_joint_pose=False, reset_gripper=False)
        
        env.move_gripper(0.5)
        time.sleep(1)

    elif user_input in {"3"}:
        env.reset(reset_joint_pose=False, reset_gripper=False)
        use_randomized_pre_rl = True

    else:
        raise RuntimeError("输入命令不合法")

    target_eef_pose_w = np.array([0.0455, -0.682, -0.136 - 0.02, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
    env.move_arm_to_eef_pose_world(target_eef_pose_w)

    if use_randomized_pre_rl:
        insert_pose_w = np.array(
            [0.0455, -0.682, -0.2, 0.64085638, 0.29883624, 0.64085638, -0.29883624],
            dtype=float,
        )
        pos_noise = np.array(
            [
                np.random.uniform(POS_RDM_RANGE[0, 0], POS_RDM_RANGE[0, 1]),
                np.random.uniform(POS_RDM_RANGE[1, 0], POS_RDM_RANGE[1, 1]),
                np.random.uniform(POS_RDM_RANGE[2, 0], POS_RDM_RANGE[2, 1]),
            ],
            dtype=float,
        )
        tilt_angle = _sample_weighted_cone_tilt(POS_RDM_RANGE[3])
        azimuth = float(np.random.uniform(0.0, 359.5 / 180.0 * np.pi))
        q_noise = np.array(
            [
                np.cos(tilt_angle / 2.0),
                np.sin(tilt_angle / 2.0) * np.cos(azimuth),
                np.sin(tilt_angle / 2.0) * np.sin(azimuth),
                0.0,
            ],
            dtype=float,
        )
        q_new = _normalize_quat_wxyz(
            _quat_multiply_wxyz(q_noise, insert_pose_w[3:7])
        )
        target_eef_pose_w_rdm = np.concatenate(
            [insert_pose_w[:3] + pos_noise, q_new],
            axis=0,
        )
        print(
            "随机化后的 pre-RL 位姿: "
            f"pos_noise={np.array2string(pos_noise, precision=4, separator=', ')} | "
            f"tilt_deg={np.rad2deg(tilt_angle):.3f} | "
            f"azimuth_deg={np.rad2deg(azimuth):.3f}"
        )
        env.move_arm_to_eef_pose_world(target_eef_pose_w_rdm)
    else:
        target_eef_pose_w = np.array([0.049, -0.65, -0.136, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

    # target_eef_pose_w = np.array([0.045, -0.682, -0.136 - 0.06 -0.007, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
    # env.move_arm_to_eef_pose_world(target_eef_pose_w)

    print(f"pose: {env.get_tcp_pose_base_state()}")

    if env is not None:
            env.close()
    if rclpy.ok():
        rclpy.shutdown()
    


if __name__ == "__main__":
    main()
