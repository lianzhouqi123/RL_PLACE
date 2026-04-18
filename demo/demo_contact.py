import os
import sys
import time
import threading

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)
WORKSPACE_ROOT = os.path.dirname(PROJECT_ROOT)
get_data_path = os.path.join(WORKSPACE_ROOT, "rm75_act", "src", "useforRL")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if get_data_path not in sys.path:
    sys.path.insert(0, get_data_path)

import rclpy
import numpy as np
import matplotlib.pyplot as plt
from developsuit.env import BaseEnv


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


def start_wrench_world_recorder(env, *, sample_interval_sec=0.005):
    """后台持续记录 world 系原始/滤波六维力，返回控制句柄。"""
    sample_interval_sec = float(sample_interval_sec)
    if sample_interval_sec <= 0.0:
        raise ValueError("`sample_interval_sec` must be positive.")

    stop_event = threading.Event()
    samples = []
    start_time = time.perf_counter()

    def record_loop():
        next_sample_time = time.perf_counter()
        while not stop_event.is_set():
            now = time.perf_counter()
            wrench_world, _ = env.get_wrench_world_state()
            wrench_world_filtered, _ = env.get_wrench_world_filtered_state()
            samples.append(
                {
                    "sample_time": now - start_time,
                    "wrench_world": np.asarray(wrench_world, dtype=float).reshape(6),
                    "wrench_world_filtered": np.asarray(
                        wrench_world_filtered,
                        dtype=float,
                    ).reshape(6),
                }
            )

            next_sample_time += sample_interval_sec
            sleep_sec = next_sample_time - time.perf_counter()
            if sleep_sec > 0.0:
                stop_event.wait(sleep_sec)
            else:
                next_sample_time = time.perf_counter()

    record_thread = threading.Thread(target=record_loop, daemon=True)
    record_thread.start()
    return {
        "stop_event": stop_event,
        "record_thread": record_thread,
        "samples": samples,
    }


def stop_wrench_world_recorder(recorder):
    """停止后台记录，并返回时间轴与 world 系原始/滤波六维力样本。"""
    recorder["stop_event"].set()
    recorder["record_thread"].join(timeout=2.0)

    samples = recorder["samples"]
    if not samples:
        empty_wrench = np.zeros((0, 6), dtype=float)
        return np.zeros(0, dtype=float), empty_wrench, empty_wrench

    sample_times = np.asarray(
        [sample["sample_time"] for sample in samples],
        dtype=float,
    )
    wrench_world = np.asarray(
        [sample["wrench_world"] for sample in samples],
        dtype=float,
    )
    wrench_world_filtered = np.asarray(
        [sample["wrench_world_filtered"] for sample in samples],
        dtype=float,
    )
    return sample_times, wrench_world, wrench_world_filtered


def plot_wrench_world(sample_times, wrench_world, wrench_world_filtered):
    """将 world 系原始/滤波六维力的 6 个分量画在同一张图上。"""
    if len(sample_times) == 0:
        raise RuntimeError("未记录到 `wrench_world` 数据，无法画图。")

    labels = ["fx", "fy", "fz", "mx", "my", "mz"]
    fig, axes = plt.subplots(6, 1, figsize=(12, 16), sharex=True, constrained_layout=True)
    for idx, label in enumerate(labels):
        axes[idx].plot(
            sample_times,
            wrench_world[:, idx],
            label=f"{label}_raw",
            linewidth=1.0,
            alpha=0.75,
        )
        axes[idx].plot(
            sample_times,
            wrench_world_filtered[:, idx],
            label=f"{label}_filtered",
            linewidth=1.4,
        )
        axes[idx].set_ylabel(label)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].legend(loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Wrench in World Frame: Raw vs Filtered")
    plt.show()


def main():
    print(f"当前demo为：\n"
          "将物块与虎钳接触，并测试六维力输出\n"
          "！！！！！涉及接触，请确保机械臂、物块、虎钳位置摆放正确！！！！！"
          )

    user_input = input("\n是否确认启动demo？[y/N]: ").strip().lower()
    if user_input not in {"y", "yes"}:
        raise RuntimeError("Demo cancelled by user.")
    env = None
    try:
        env = BaseEnv(get_data_path, config=ENV_CONFIG)

        # env.reset(reset_joint_pose=False)
        # env.reset(target_pose_b=np.array([0.1, 0.4, 0.4, 0.5, 0.5, 0.5, 0.5]))

        user_input = input("\n是否需要重新夹取物块，如果需要，则请在摆放好物块后输入1，如果无需夹取，则将直接开始接触，输入2 [1/2]: ").strip().lower()
        if user_input in {"1"}:
            env.reset(target_joint_6d=np.array([0, -1.2, 1.2, 0, 1.4, np.pi/2]))

            target_eef_pose_w = np.array([-0.019, -0.5, -0.1, 0, -0.7071068, 0, 0.7071068])
            env.move_arm_to_eef_pose_world(target_eef_pose_w)

            target_eef_pose_w = np.array([-0.119, -0.4, -0.35, 0, -0.7071068, 0, 0.7071068])
            env.move_arm_to_eef_pose_world(target_eef_pose_w)

            target_eef_pose_w = np.array([-0.119, -0.4, -0.4, 0, -0.7071068, 0, 0.7071068])
            env.move_arm_to_eef_pose_world(target_eef_pose_w)
            
            env.move_gripper(0)
            time.sleep(1)

            target_eef_pose_w = np.array([-0.119, -0.4, -0.35, 0, -0.7071068, 0, 0.7071068])
            env.move_arm_to_eef_pose_world(target_eef_pose_w)

            target_eef_pose_w = np.array([-0.019, -0.5, -0.1, 0, -0.7071068, 0, 0.7071068])
            env.move_arm_to_eef_pose_world(target_eef_pose_w)
            
        elif user_input in {"2"}:
            env.reset(reset_joint_pose=False, reset_gripper=False)
        else:
            raise RuntimeError("输入命令不合法")
        
        target_eef_pose_w = np.array([0.045, -0.682, -0.1, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        target_eef_pose_w = np.array([0.045, -0.682, -0.136, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        recorder = start_wrench_world_recorder(
            env,
            sample_interval_sec=0.005,
        )
        print("已开始后台记录 `wrench_world` 与 `wrench_world_filtered`。")

        target_eef_pose_w = np.array([0.045, -0.682, -0.136 - 0.06, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        time.sleep(5)

        target_eef_pose_w = np.array([0.045, -0.682, -0.136, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        sample_times, wrench_world, wrench_world_filtered = stop_wrench_world_recorder(
            recorder
        )
        print("已停止后台记录 `wrench_world` 与 `wrench_world_filtered`。")

        target_eef_pose_w = np.array([0.045, -0.682, -0.1, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        plot_wrench_world(sample_times, wrench_world, wrench_world_filtered)

        print(f"pose: {env.get_tcp_pose_base_state()}")
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()
    


if __name__ == "__main__":
    main()
