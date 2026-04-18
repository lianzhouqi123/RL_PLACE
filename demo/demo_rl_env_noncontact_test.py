import os
import sys
import time

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)
WORKSPACE_ROOT = os.path.dirname(PROJECT_ROOT)
get_data_path = os.path.join(WORKSPACE_ROOT, "rm75_act", "src", "useforRL")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if get_data_path not in sys.path:
    sys.path.insert(0, get_data_path)

import numpy as np
import rclpy

from developsuit.env import RLEnv


ENV_CONFIG = {
    "admittance_dt": 0.01,
    "rl_dt": 0.01,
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


def format_array(values, precision=4):
    values = np.asarray(values, dtype=float)
    return np.array2string(
        values,
        precision=precision,
        suppress_small=False,
        separator=", ",
    )


def run_velocity_segment(env, velocity_cmd, duration_sec, *, label):
    """在后台伺服持续运行时，设置一段固定速度并汇总反馈统计。"""
    velocity_cmd = np.asarray(velocity_cmd, dtype=float).reshape(6)
    duration_sec = float(duration_sec)
    if duration_sec <= 0.0:
        raise ValueError("`duration_sec` must be positive.")

    env.start_servo(sync_from_robot=False)
    env.set_target_velocity(velocity_cmd)

    num_polls = max(1, int(np.ceil(duration_sec / float(env.rl_dt))))
    poll_wall_times = []
    microstep_dt = []
    microstep_dt_raw = []
    wrench_clean_samples = []
    final_info = {}
    seen_servo_iterations = set()
    segment_start_time = time.perf_counter()

    print(
        f"\n[{label}] 开始，共 {num_polls} 次前台轮询，"
        f"velocity_cmd = {format_array(velocity_cmd, precision=5)}, "
        f"command_transport = canfd, "
        f"command_follow = {env.command_follow}, "
        f"trajectory_connect = {env.command_trajectory_connect}"
    )

    next_poll_time = segment_start_time
    for poll_idx in range(num_polls):
        if poll_idx == num_polls - 1:
            deadline = segment_start_time + duration_sec
            remaining = deadline - time.perf_counter()
            if remaining > 0.0:
                time.sleep(remaining)
        else:
            next_poll_time += float(env.rl_dt)
            sleep_sec = next_poll_time - time.perf_counter()
            if sleep_sec > 0.0:
                time.sleep(sleep_sec)

        servo_info = env.get_latest_servo_info()
        final_info = servo_info
        poll_wall_times.append(float(time.perf_counter() - segment_start_time))
        servo_iteration = int(servo_info["servo_iteration"])
        if servo_iteration not in seen_servo_iterations:
            seen_servo_iterations.add(servo_iteration)
            microstep_dt.append(float(servo_info["control_dt_sec"]))
            microstep_dt_raw.append(float(servo_info["raw_dt_sec"]))
        wrench_clean_samples.append(env.wrench_world_filtered_clean.copy())

        if poll_idx % 20 == 0 or poll_idx == num_polls - 1:
            actual_pose_w = np.asarray(servo_info["actual_pose_w"], dtype=float).reshape(7)
            print(
                f"[{label}] poll={poll_idx:03d} "
                f"pose_z={actual_pose_w[2]:.4f} "
                f"fz_clean={env.wrench_world_filtered_clean[2]:.4f} "
                f"ik_fail={servo_info['ik_fail']} "
                f"servo_iter={servo_iteration} "
                f"transport=canfd "
                f"follow={env.command_follow} "
                f"trajectory_connect={env.command_trajectory_connect}"
            )

        if servo_info.get("ik_fail", False):
            raise RuntimeError(f"[{label}] IK 失败，已中止。")

        if servo_info.get("servo_error") is not None:
            raise RuntimeError(
                f"[{label}] 伺服线程异常，错误为: {servo_info['servo_error']}"
            )

    env.set_target_velocity(np.zeros(6, dtype=float))

    wrench_clean_samples = np.asarray(wrench_clean_samples, dtype=float)
    summary = {
        "label": label,
        "final_info": final_info,
        "poll_wall_times": np.asarray(poll_wall_times, dtype=float),
        "microstep_dt": np.asarray(microstep_dt, dtype=float),
        "microstep_dt_raw": np.asarray(microstep_dt_raw, dtype=float),
        "wrench_clean_samples": wrench_clean_samples,
    }
    return summary


def print_segment_summary(summary):
    """输出某一速度段的关键统计信息。"""
    label = summary["label"]
    poll_wall_times = summary["poll_wall_times"]
    microstep_dt = summary["microstep_dt"]
    microstep_dt_raw = summary["microstep_dt_raw"]
    wrench_clean_samples = summary["wrench_clean_samples"]

    print(f"\n[{label}] 统计结果")
    print(
        f"[{label}] poll_elapsed_sec mean/std/max = "
        f"{poll_wall_times.mean():.4f} / {poll_wall_times.std():.4f} / {poll_wall_times.max():.4f}"
    )
    print(
        f"[{label}] servo_control_dt mean/std/max = "
        f"{microstep_dt.mean():.4f} / {microstep_dt.std():.4f} / {microstep_dt.max():.4f}"
    )
    print(
        f"[{label}] servo_raw_dt mean/std/max = "
        f"{microstep_dt_raw.mean():.4f} / {microstep_dt_raw.std():.4f} / {microstep_dt_raw.max():.4f}"
    )
    print(
        f"[{label}] wrench_clean mean = {format_array(wrench_clean_samples.mean(axis=0))}"
    )
    print(
        f"[{label}] wrench_clean std  = {format_array(wrench_clean_samples.std(axis=0))}"
    )


def main():
    print(
        "当前脚本为：\n"
        "RLEnv 非接触安全自检。\n"
        "它不会主动压向虎钳，只会在当前位置附近进行静止与微小上抬测试。\n"
        "请确认末端当前处于自由空间，且上方至少有几厘米余量。"
    )

    user_input = input("\n是否确认启动非接触测试？[y/N]: ").strip().lower()
    if user_input not in {"y", "yes"}:
        raise RuntimeError("Demo cancelled by user.")

    env = None
    try:
        env = RLEnv(get_data_path, config=ENV_CONFIG)
        print(
            f"\n当前命令模式: servo_mode=True, "
            f"command_transport=canfd, "
            f"command_follow={env.command_follow}, "
            f"trajectory_connect={env.command_trajectory_connect}"
        )

        pose_w_start, _ = env.get_eef_pose_world_state()
        print(f"\n当前 EEF world pose = {format_array(pose_w_start)}")
        print("开始保持当前位置，不执行自动 reset 到预设姿态。")

        env.reset(
            reset_joint_pose=False,
            reset_gripper=False,
            capture_wrench_bias=False,
        )

        print("\n开始静止测量 world 系滤波六维力偏置...")
        bias_info = env.measure_wrench_world_bias(duration_sec=1.5, sample_interval_sec=0.01)
        print(f"wrench_bias      = {format_array(bias_info['wrench_bias'])}")
        print(f"wrench_bias_std  = {format_array(bias_info['wrench_bias_std'])}")
        print(f"num_samples      = {bias_info['num_samples']}")
        print(f"actual_duration  = {bias_info['duration_sec']:.3f} s")
        print(f"clean_wrench_now = {format_array(env.wrench_world_filtered_clean)}")
        env.start_servo(sync_from_robot=True)
        print(f"servo_running    = {env.servo_running}")

        zero_summary = run_velocity_segment(
            env,
            velocity_cmd=np.zeros(6, dtype=float),
            duration_sec=1.0,
            label="ZeroHold",
        )
        print_segment_summary(zero_summary)

        up_summary = run_velocity_segment(
            env,
            velocity_cmd=np.array([0.0, 0.0, 0.004, 0.0, 0.0, 0.0], dtype=float),
            duration_sec=1.0,
            label="LiftUp",
        )
        print_segment_summary(up_summary)

        hold_summary = run_velocity_segment(
            env,
            velocity_cmd=np.zeros(6, dtype=float),
            duration_sec=1.0,
            label="HoldAfterLift",
        )
        print_segment_summary(hold_summary)

        pose_w_end, _ = env.get_eef_pose_world_state()
        displacement = np.asarray(pose_w_end[:3], dtype=float) - np.asarray(
            pose_w_start[:3],
            dtype=float,
        )
        print("\n最终结果")
        print(f"start_pose_w = {format_array(pose_w_start)}")
        print(f"end_pose_w   = {format_array(pose_w_end)}")
        print(f"delta_pos_w  = {format_array(displacement)}")
        print(f"clean_wrench = {format_array(env.wrench_world_filtered_clean)}")

        print(
            "\n如果以上过程无异常、IK 不报错、servo 时序稳定、"
            "clean wrench 在非接触下接近 0，就说明 RLEnv 基本链路正常。"
        )
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
