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

import matplotlib.pyplot as plt
import numpy as np
import rclpy

from developsuit.env import RLEnv


TEST_DURATION_SEC = 10.0
SAMPLE_INTERVAL_SEC = 0.01
PRINT_INTERVAL_SEC = 0.5
MAX_TRANSLATION_DISPLACEMENT_M = 0.1
MAX_FORCE_NORM_N = 20.0
MAX_TORQUE_NORM_NM = 2.0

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


def record_compliance_test(
    env,
    *,
    duration_sec,
    sample_interval_sec,
    print_interval_sec,
    max_translation_displacement_m,
    max_force_norm_n,
    max_torque_norm_nm,
):
    duration_sec = float(duration_sec)
    sample_interval_sec = float(sample_interval_sec)
    print_interval_sec = float(print_interval_sec)

    if duration_sec <= 0.0:
        raise ValueError("`duration_sec` must be positive.")
    if sample_interval_sec <= 0.0:
        raise ValueError("`sample_interval_sec` must be positive.")
    if print_interval_sec <= 0.0:
        raise ValueError("`print_interval_sec` must be positive.")

    start_pose_w, _ = env.get_eef_pose_world_state()
    start_pose_w = np.asarray(start_pose_w, dtype=float).reshape(7)
    start_command_pose_w = np.asarray(
        env.get_latest_servo_info()["command_pose_w"],
        dtype=float,
    ).reshape(7)

    samples = []
    stop_reason = "time_limit"
    start_time = time.perf_counter()
    next_sample_time = start_time
    next_print_time = start_time

    while True:
        now = time.perf_counter()
        elapsed = now - start_time
        if elapsed >= duration_sec:
            break

        pose_w, _ = env.get_eef_pose_world_state()
        pose_w = np.asarray(pose_w, dtype=float).reshape(7)
        wrench_world_filtered_clean = np.asarray(
            env.wrench_world_filtered_clean,
            dtype=float,
        ).reshape(6)
        servo_info = env.get_latest_servo_info()

        delta_pos_w = pose_w[:3] - start_pose_w[:3]
        command_pose_w = servo_info["command_pose_w"]
        if command_pose_w is None:
            command_pose_w = np.full(7, np.nan, dtype=float)
        else:
            command_pose_w = np.asarray(command_pose_w, dtype=float).reshape(7)
        command_delta_pos_w = command_pose_w[:3] - start_pose_w[:3]
        force_norm = float(np.linalg.norm(wrench_world_filtered_clean[:3]))
        torque_norm = float(np.linalg.norm(wrench_world_filtered_clean[3:]))
        translation_displacement = float(np.linalg.norm(delta_pos_w))

        sample = {
            "time_sec": elapsed,
            "pose_w": pose_w.copy(),
            "delta_pos_w": delta_pos_w.copy(),
            "command_pose_w": command_pose_w.copy(),
            "command_delta_pos_w": command_delta_pos_w.copy(),
            "wrench_world_filtered_clean": wrench_world_filtered_clean.copy(),
            "servo_iteration": int(servo_info["servo_iteration"]),
            "servo_control_dt_sec": float(servo_info["control_dt_sec"]),
            "servo_raw_dt_sec": float(servo_info["raw_dt_sec"]),
            "ik_fail": bool(servo_info["ik_fail"]),
            "servo_error": servo_info["servo_error"],
        }
        samples.append(sample)

        if now >= next_print_time:
            print(
                f"[CompliancePush] t={elapsed:5.2f}s "
                f"delta_pos_w={format_array(delta_pos_w, precision=4)} "
                f"cmd_delta_pos_w={format_array(command_delta_pos_w, precision=4)} "
                f"f_clean={format_array(wrench_world_filtered_clean[:3], precision=4)} "
                f"m_clean={format_array(wrench_world_filtered_clean[3:], precision=4)} "
                f"servo_iter={servo_info['servo_iteration']}"
            )
            next_print_time += print_interval_sec

        if sample["ik_fail"]:
            stop_reason = "ik_fail"
            break

        if sample["servo_error"] is not None:
            stop_reason = f"servo_error: {sample['servo_error']}"
            break

        if translation_displacement > float(max_translation_displacement_m):
            stop_reason = (
                "translation_displacement_limit: "
                f"{translation_displacement:.4f} m > {max_translation_displacement_m:.4f} m"
            )
            break

        if force_norm > float(max_force_norm_n):
            stop_reason = (
                f"force_norm_limit: {force_norm:.4f} N > {max_force_norm_n:.4f} N"
            )
            break

        if torque_norm > float(max_torque_norm_nm):
            stop_reason = (
                f"torque_norm_limit: {torque_norm:.4f} Nm > {max_torque_norm_nm:.4f} Nm"
            )
            break

        next_sample_time += sample_interval_sec
        sleep_sec = next_sample_time - time.perf_counter()
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)
        else:
            next_sample_time = time.perf_counter()

    if not samples:
        raise RuntimeError("No compliance test samples were collected.")

    sample_times = np.asarray([sample["time_sec"] for sample in samples], dtype=float)
    pose_world = np.asarray([sample["pose_w"] for sample in samples], dtype=float)
    delta_pos_world = np.asarray(
        [sample["delta_pos_w"] for sample in samples],
        dtype=float,
    )
    command_pose_world = np.asarray(
        [sample["command_pose_w"] for sample in samples],
        dtype=float,
    )
    command_delta_pos_world = np.asarray(
        [sample["command_delta_pos_w"] for sample in samples],
        dtype=float,
    )
    wrench_world_filtered_clean = np.asarray(
        [sample["wrench_world_filtered_clean"] for sample in samples],
        dtype=float,
    )
    servo_control_dt = np.asarray(
        [sample["servo_control_dt_sec"] for sample in samples],
        dtype=float,
    )
    servo_raw_dt = np.asarray(
        [sample["servo_raw_dt_sec"] for sample in samples],
        dtype=float,
    )

    return {
        "start_pose_w": start_pose_w.copy(),
        "start_command_pose_w": start_command_pose_w.copy(),
        "end_pose_w": pose_world[-1].copy(),
        "end_command_pose_w": command_pose_world[-1].copy(),
        "sample_times": sample_times,
        "pose_world": pose_world,
        "delta_pos_world": delta_pos_world,
        "command_pose_world": command_pose_world,
        "command_delta_pos_world": command_delta_pos_world,
        "wrench_world_filtered_clean": wrench_world_filtered_clean,
        "servo_control_dt": servo_control_dt,
        "servo_raw_dt": servo_raw_dt,
        "stop_reason": stop_reason,
        "actual_duration_sec": float(sample_times[-1]),
    }


def plot_compliance_test_results(results):
    sample_times = results["sample_times"]
    pose_world = results["pose_world"]
    delta_pos_world = results["delta_pos_world"]
    command_pose_world = results["command_pose_world"]
    command_delta_pos_world = results["command_delta_pos_world"]
    wrench_world_filtered_clean = results["wrench_world_filtered_clean"]

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(13, 15),
        sharex=True,
        constrained_layout=True,
    )

    position_labels = ["x", "y", "z"]
    for idx, label in enumerate(position_labels):
        axes[0].plot(
            sample_times,
            pose_world[:, idx],
            label=f"actual_pose_{label}_w",
            linewidth=1.6,
        )
        axes[0].plot(
            sample_times,
            command_pose_world[:, idx],
            label=f"command_pose_{label}_w",
            linewidth=1.3,
            linestyle="--",
        )
    axes[0].set_ylabel("Position (m)")
    axes[0].set_title("EEF Position in World Frame: Actual vs Command")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    for idx, label in enumerate(position_labels):
        axes[1].plot(
            sample_times,
            delta_pos_world[:, idx],
            label=f"actual_delta_{label}_w",
            linewidth=1.6,
        )
        axes[1].plot(
            sample_times,
            command_delta_pos_world[:, idx],
            label=f"command_delta_{label}_w",
            linewidth=1.3,
            linestyle="--",
        )
    axes[1].set_ylabel("Delta Position (m)")
    axes[1].set_title("EEF Delta Position Relative to Test Start: Actual vs Command")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    wrench_labels = ["fx", "fy", "fz", "mx", "my", "mz"]
    for idx, label in enumerate(wrench_labels):
        axes[2].plot(
            sample_times,
            wrench_world_filtered_clean[:, idx],
            label=label,
            linewidth=1.3,
        )
    axes[2].set_ylabel("Wrench")
    axes[2].set_title("Filtered Clean Wrench in World Frame")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", ncol=3)

    axes[3].plot(
        sample_times,
        results["servo_control_dt"],
        label="servo_control_dt",
        linewidth=1.3,
    )
    axes[3].plot(
        sample_times,
        results["servo_raw_dt"],
        label="servo_raw_dt",
        linewidth=1.1,
        linestyle="--",
    )
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("dt (s)")
    axes[3].set_title("Servo Timing")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="upper right")

    fig.suptitle("RLEnv Compliance Push Test", fontsize=14)
    plt.show()


def main():
    print(
        "当前脚本为：\n"
        "RLEnv 末端柔顺推压测试。\n"
        f"它会在原地启动伺服模式并保持零速度 {TEST_DURATION_SEC} 秒。\n"
        "请仅在自由空间内、用软物体轻推末端，不要让机械臂接触桌面、虎钳或刚性障碍物。"
    )
    print(
        "\n测试期间会记录：\n"
        "1. 末端 world 系位置\n"
        "2. 末端相对起点的 world 系位移\n"
        "3. world 系滤波 clean 六维力\n"
        "测试结束后会自动画图。"
    )

    user_input = input("\n是否确认启动柔顺推压测试？[y/N]: ").strip().lower()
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
        bias_info = env.measure_wrench_world_bias(
            duration_sec=1.5,
            sample_interval_sec=0.01,
        )
        print(f"wrench_bias      = {format_array(bias_info['wrench_bias'])}")
        print(f"wrench_bias_std  = {format_array(bias_info['wrench_bias_std'])}")
        print(f"num_samples      = {bias_info['num_samples']}")
        print(f"actual_duration  = {bias_info['duration_sec']:.3f} s")
        print(f"clean_wrench_now = {format_array(env.wrench_world_filtered_clean)}")

        env.start_servo(sync_from_robot=True)
        env.set_target_velocity(np.zeros(6, dtype=float))
        print(f"servo_running    = {env.servo_running}")

        print(
            "\n开始 15 秒柔顺推压测试。\n"
            "你现在可以在自由空间内用软物体轻推末端，观察其是否柔顺。\n"
            f"安全阈值: max_translation={MAX_TRANSLATION_DISPLACEMENT_M:.3f} m, "
            f"max_force_norm={MAX_FORCE_NORM_N:.1f} N, "
            f"max_torque_norm={MAX_TORQUE_NORM_NM:.1f} Nm"
        )

        results = record_compliance_test(
            env,
            duration_sec=TEST_DURATION_SEC,
            sample_interval_sec=SAMPLE_INTERVAL_SEC,
            print_interval_sec=PRINT_INTERVAL_SEC,
            max_translation_displacement_m=MAX_TRANSLATION_DISPLACEMENT_M,
            max_force_norm_n=MAX_FORCE_NORM_N,
            max_torque_norm_nm=MAX_TORQUE_NORM_NM,
        )

        env.set_target_velocity(np.zeros(6, dtype=float))

        print("\n测试结束")
        print(f"stop_reason     = {results['stop_reason']}")
        print(f"actual_duration = {results['actual_duration_sec']:.3f} s")
        print(f"start_pose_w    = {format_array(results['start_pose_w'])}")
        print(f"end_pose_w      = {format_array(results['end_pose_w'])}")
        print(f"start_cmd_pose_w= {format_array(results['start_command_pose_w'])}")
        print(f"end_cmd_pose_w  = {format_array(results['end_command_pose_w'])}")
        print(
            "max_abs_delta_w = "
            f"{format_array(np.max(np.abs(results['delta_pos_world']), axis=0))}"
        )
        print(
            "max_abs_cmd_delta_w = "
            f"{format_array(np.nanmax(np.abs(results['command_delta_pos_world']), axis=0))}"
        )
        print(
            "max_abs_wrench  = "
            f"{format_array(np.max(np.abs(results['wrench_world_filtered_clean']), axis=0))}"
        )
        print(
            "servo_dt mean/std/max = "
            f"{results['servo_control_dt'].mean():.4f} / "
            f"{results['servo_control_dt'].std():.4f} / "
            f"{results['servo_control_dt'].max():.4f}"
        )

        plot_compliance_test_results(results)
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
