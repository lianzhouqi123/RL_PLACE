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


def main():
    print(f"当前demo为：\n"
          "重新将物块放到初始位置")

    user_input = input("\n是否确认启动demo？[y/N]: ").strip().lower()
    if user_input not in {"y", "yes"}:
        raise RuntimeError("Demo cancelled by user.")
    env = BaseEnv(get_data_path, config=ENV_CONFIG)

    env.reset(reset_joint_pose=False, reset_gripper=False)

    # target_eef_pose_w = env.get_eef_pose_world_state()[0] + np.array([0., 0, 0.1, 0, 0, 0, 0])
    # env.move_arm_to_eef_pose_world(target_eef_pose_w)

    target_joint_6d=np.array([0, -1.2, 1.2, 0, 1.4, np.pi/2])
    env.move_arm_joints_6d(target_joint_6d)

    target_eef_pose_w = np.array([-0.019, -0.5, -0.1, 0, -0.7071068, 0, 0.7071068])
    env.move_arm_to_eef_pose_world(target_eef_pose_w)

    target_eef_pose_w = np.array([-0.119, -0.4, -0.35, 0, -0.7071068, 0, 0.7071068])
    env.move_arm_to_eef_pose_world(target_eef_pose_w)

    target_eef_pose_w = np.array([-0.119, -0.4, -0.4, 0, -0.7071068, 0, 0.7071068])
    env.move_arm_to_eef_pose_world(target_eef_pose_w)
    
    env.move_gripper(1)
    time.sleep(1)

    target_eef_pose_w = np.array([-0.119, -0.4, -0.35, 0, -0.7071068, 0, 0.7071068])
    env.move_arm_to_eef_pose_world(target_eef_pose_w)

    target_eef_pose_w = np.array([-0.019, -0.5, -0.1, 0, -0.7071068, 0, 0.7071068])
    env.move_arm_to_eef_pose_world(target_eef_pose_w)

    target_joint_6d=np.array([0, -1.2, 1.2, 0, 1.4, np.pi/2])
    env.move_arm_joints_6d(target_joint_6d)

    if env is not None:
            env.close()
    if rclpy.ok():
        rclpy.shutdown()
    


if __name__ == "__main__":
    main()
