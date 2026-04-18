import os
import sys
import time
import threading
from datetime import datetime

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

from developsuit.env import BaseEnv


# `BaseEnv` 的初始化配置集中放在模块顶部，便于统一调参和复用。
ENV_CONFIG = {
    # 后台六维力低通滤波线程的更新周期。
    "wrench_filter_period_sec": 0.005,
    # 六维力低通滤波截止频率；越小越平滑，越大响应越快。
    "wrench_filter_cutoff_hz": 10.0,
    # EEF 相对 TCP 沿局部 Z 轴的几何偏移，用于速度接口换算。
    "tcp_to_eef_offset_z_m": 0.019,
    # world/base 坐标变换使用的 base 位姿。
    "base_pose": np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, -0.70710678, 0.70710678],
        dtype=float,
    ),
}


def _format_array(values, precision=4):
    values = np.asarray(values, dtype=float)
    return np.array2string(
        values,
        precision=precision,
        separator=", ",
        suppress_small=False,
    )


def _record_velocity_dataset(env, motion_targets_6d, *, sample_period_sec=0.02, move_speed=10):
    samples = []
    stop_event = threading.Event()
    start_wall_time = time.perf_counter()

    def sample_loop():
        while not stop_event.is_set():
            sample_time = time.perf_counter() - start_wall_time
            qpos_6d, qpos_time = env.get_qpos_state_6d()
            qvel_6d, qvel_time = env.get_qvel_state_6d()
            tcp_vel_base, _ = env.get_tcp_vel_base(q_6d=qpos_6d, qvel_6d=qvel_6d)
            eef_vel_base, _ = env.get_eef_vel_base(q_6d=qpos_6d, qvel_6d=qvel_6d)
            tcp_vel_world, _ = env.get_tcp_vel_world(q_6d=qpos_6d, qvel_6d=qvel_6d)
            eef_vel_world, _ = env.get_eef_vel_world(q_6d=qpos_6d, qvel_6d=qvel_6d)

            samples.append(
                dict(
                    sample_time=sample_time,
                    qpos_time=float(np.asarray(qpos_time, dtype=float).reshape(-1)[0]),
                    qvel_time=float(np.asarray(qvel_time, dtype=float).reshape(-1)[0]),
                    qpos_6d=np.asarray(qpos_6d, dtype=float).reshape(6),
                    qvel_6d=np.asarray(qvel_6d, dtype=float).reshape(6),
                    tcp_vel_base=np.asarray(tcp_vel_base, dtype=float).reshape(6),
                    eef_vel_base=np.asarray(eef_vel_base, dtype=float).reshape(6),
                    tcp_vel_world=np.asarray(tcp_vel_world, dtype=float).reshape(6),
                    eef_vel_world=np.asarray(eef_vel_world, dtype=float).reshape(6),
                )
            )
            stop_event.wait(sample_period_sec)

    sampler_thread = threading.Thread(target=sample_loop, daemon=True)
    sampler_thread.start()

    try:
        print("\n开始采样，先静止记录 1.0 s。")
        time.sleep(1.0)

        for index, target_joint_6d in enumerate(motion_targets_6d, start=1):
            print(
                f"\n执行第 {index}/{len(motion_targets_6d)} 段测试运动，"
                f"目标关节角 6d(rad): {_format_array(target_joint_6d)}"
            )
            env.move_arm_joints_6d(
                target_joint_6d=target_joint_6d,
                speed=move_speed,
                block=True,
                timeout_sec=15.0,
                interval_sec=0.01,
                position_tolerance=0.03,
                stable_reads=2,
            )
            time.sleep(0.8)

        print("\n测试运动结束，再静止记录 1.0 s。")
        time.sleep(1.0)
    finally:
        stop_event.set()
        sampler_thread.join(timeout=2.0)

    if not samples:
        raise RuntimeError("未采集到任何速度样本。")

    dataset = {}
    for key in samples[0]:
        dataset[key] = np.asarray([sample[key] for sample in samples], dtype=float)
    return dataset


def _estimate_qvel_from_qpos(sample_time, qpos_6d):
    sample_time = np.asarray(sample_time, dtype=float).reshape(-1)
    qpos_6d = np.asarray(qpos_6d, dtype=float)
    if sample_time.size < 2:
        return np.zeros((0,), dtype=float), np.zeros((0, 6), dtype=float)

    dt = np.diff(sample_time)
    valid = dt > 1e-6
    if not np.any(valid):
        return np.zeros((0,), dtype=float), np.zeros((0, 6), dtype=float)

    qvel_fd = np.diff(qpos_6d, axis=0)[valid] / dt[valid, None]
    qvel_fd_time = 0.5 * (sample_time[1:] + sample_time[:-1])
    qvel_fd_time = qvel_fd_time[valid]
    return qvel_fd_time, qvel_fd


def _print_dataset_summary(dataset):
    sample_time = dataset["sample_time"]
    qpos_time = dataset["qpos_time"]
    qvel_time = dataset["qvel_time"]
    qvel_6d = dataset["qvel_6d"]
    tcp_vel_base = dataset["tcp_vel_base"]
    eef_vel_base = dataset["eef_vel_base"]
    tcp_vel_world = dataset["tcp_vel_world"]
    eef_vel_world = dataset["eef_vel_world"]
    qvel_fd_time, qvel_fd = _estimate_qvel_from_qpos(sample_time, dataset["qpos_6d"])

    duration_sec = float(sample_time[-1] - sample_time[0]) if sample_time.size > 1 else 0.0
    qvel_peak = np.max(np.abs(qvel_6d), axis=0)

    print("\n采样总结")
    print(f"样本数: {sample_time.size}")
    print(f"采样时长(s): {duration_sec:.3f}")
    print(f"qvel 峰值(rad/s): {_format_array(qvel_peak)}")
    if qpos_time.size > 1:
        qpos_monotonic_ratio = np.mean(np.diff(qpos_time) > 0.0)
        print(f"qpos_time 递增比例: {qpos_monotonic_ratio:.3f}")
    if qvel_time.size > 1:
        qvel_monotonic_ratio = np.mean(np.diff(qvel_time) > 0.0)
        print(f"qvel_time 递增比例: {qvel_monotonic_ratio:.3f}")

    if qvel_fd_time.size > 0:
        qvel_mid = 0.5 * (qvel_6d[1:] + qvel_6d[:-1])
        qvel_rms_error = np.sqrt(np.mean((qvel_mid - qvel_fd) ** 2, axis=0))
        print(f"qvel 与 qpos 差分估计的 RMS 误差(rad/s): {_format_array(qvel_rms_error)}")
    else:
        print("qvel 与 qpos 差分估计: 样本不足，未计算。")

    tcp_linear_norm_diff = np.max(
        np.abs(
            np.linalg.norm(tcp_vel_base[:, :3], axis=1)
            - np.linalg.norm(tcp_vel_world[:, :3], axis=1)
        )
    )
    tcp_angular_norm_diff = np.max(
        np.abs(
            np.linalg.norm(tcp_vel_base[:, 3:], axis=1)
            - np.linalg.norm(tcp_vel_world[:, 3:], axis=1)
        )
    )
    eef_linear_gap = np.max(
        np.linalg.norm(eef_vel_base[:, :3] - tcp_vel_base[:, :3], axis=1)
    )
    eef_angular_gap = np.max(
        np.linalg.norm(eef_vel_base[:, 3:] - tcp_vel_base[:, 3:], axis=1)
    )

    print(f"TCP 在线速度范数下 base/world 最大差值: {tcp_linear_norm_diff:.6e}")
    print(f"TCP 在角速度范数下 base/world 最大差值: {tcp_angular_norm_diff:.6e}")
    print(f"EEF 与 TCP 线速度最大差值(base): {eef_linear_gap:.6e}")
    print(f"EEF 与 TCP 角速度最大差值(base): {eef_angular_gap:.6e}")

    if np.all(qvel_peak < 1e-3):
        print("警告: qvel 基本全为 0，建议先检查 /left/rm_driver/udp_joint_speed 是否正常发布。")


def _plot_velocity_dashboard(dataset, output_path):
    sample_time = dataset["sample_time"]
    qvel_6d = dataset["qvel_6d"]
    qvel_fd_time, qvel_fd = _estimate_qvel_from_qpos(sample_time, dataset["qpos_6d"])

    row_specs = [
        ("qvel_6d (rad/s)", qvel_6d, ["q1", "q2", "q4", "q5", "q6", "q7"]),
        ("tcp_vel_base", dataset["tcp_vel_base"], ["vx", "vy", "vz", "wx", "wy", "wz"]),
        ("eef_vel_base", dataset["eef_vel_base"], ["vx", "vy", "vz", "wx", "wy", "wz"]),
        ("tcp_vel_world", dataset["tcp_vel_world"], ["vx", "vy", "vz", "wx", "wy", "wz"]),
        ("eef_vel_world", dataset["eef_vel_world"], ["vx", "vy", "vz", "wx", "wy", "wz"]),
    ]

    fig, axes = plt.subplots(len(row_specs), 6, figsize=(24, 14), sharex=True)
    fig.suptitle("Jacobian Velocity Test Dashboard", fontsize=18)

    for row_idx, (row_name, values, labels) in enumerate(row_specs):
        for col_idx in range(6):
            ax = axes[row_idx, col_idx]
            ax.plot(sample_time, values[:, col_idx], linewidth=1.6, label=row_name)
            ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
            ax.grid(True, alpha=0.3)

            if row_idx == 0 and qvel_fd_time.size > 0:
                ax.plot(
                    qvel_fd_time,
                    qvel_fd[:, col_idx],
                    linestyle="--",
                    linewidth=1.1,
                    label="fd(qpos)",
                )

            if row_idx == 0:
                ax.set_title(labels[col_idx])
            if col_idx == 0:
                ax.set_ylabel(row_name)
            if row_idx == len(row_specs) - 1:
                ax.set_xlabel("time (s)")

    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    # fig.savefig(output_path, dpi=160)
    # print(f"\n图像已保存到: {output_path}")
    plt.show()


def main():
    print(
        "当前 demo 为：\n"
        "测试 qvel 与 4 个速度接口：\n"
        "get_tcp_vel_base / get_eef_vel_base / get_tcp_vel_world / get_eef_vel_world\n"
        "脚本会自动执行一组较小的关节运动，并连续画出 6 维速度曲线。\n"
        "你可以一边观察真机运动方向与快慢，一边结合图像判断结果是否合理。"
    )

    # reset_joint_6d = np.array([0.0, -1.2, 1.2, 0.0, 1.4, np.pi / 2], dtype=float)
    # motion_targets_6d = [
    #     np.array([0.18, -1.05, 1.05, 0.12, 1.25, 1.40], dtype=float),
    #     np.array([-0.18, -1.30, 1.30, -0.12, 1.55, 1.75], dtype=float),
    #     np.array([0.10, -1.10, 1.10, 0.18, 1.30, 1.55], dtype=float),
    #     reset_joint_6d.copy(),
    # ]

    reset_joint_6d = np.array([0.0, 0, 0, 0.0, 0, 0], dtype=float)
    motion_targets_6d = [
        np.array([0.0, 0, 0, 0.0, np.pi/2, 0], dtype=float),
        np.array([0.0, 0, 0, 0.0, 0, 0], dtype=float),
        np.array([np.pi/2, 0, 0, 0.0, 0, 0], dtype=float),
        np.array([np.pi/2, 0, 0, 0.0, np.pi/2, 0], dtype=float),
        np.array([np.pi/2, 0, 0, 0.0, 0, 0], dtype=float),
        np.array([0.0, 0, 0, 0.0, 0, 0], dtype=float),
    ]

    output_dir = os.path.join(DEMO_DIR, "outputs")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(
        output_dir,
        f"demo_test_jac_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
    )

    print(f"\n重置位姿 6d(rad): {_format_array(reset_joint_6d)}")
    print("测试目标序列:")
    for index, target in enumerate(motion_targets_6d, start=1):
        print(f"  {index}. {_format_array(target)}")

    user_input = input("\n请确认周围安全且允许机械臂自动运动，是否启动 demo？[y/N]: ").strip().lower()
    if user_input not in {"y", "yes"}:
        raise RuntimeError("Demo cancelled by user.")

    env = None
    try:
        env = BaseEnv(get_data_path, config=ENV_CONFIG)
        env.reset(target_joint_6d=reset_joint_6d, speed=20, position_tolerance=0.03)

        user_input = input(
            "\n机械臂已到达测试初始位姿。按回车开始采样和自动运动，输入 n 取消: "
        ).strip().lower()
        if user_input in {"n", "no"}:
            raise RuntimeError("Demo cancelled by user.")

        dataset = _record_velocity_dataset(
            env,
            motion_targets_6d,
            sample_period_sec=0.02,
            move_speed=20,
        )
        _print_dataset_summary(dataset)
        _plot_velocity_dashboard(dataset, output_path)
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
