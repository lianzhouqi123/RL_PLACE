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
          "恢复到初始位置，请确保机械臂未夹取物块\n"
          "若已夹取物块，则通过 demo/demo_reset_put_stock.py 将物块放回转运台"
          )

    user_input = input("\n是否确认启动demo？[y/N]: ").strip().lower()
    if user_input not in {"y", "yes"}:
        raise RuntimeError("Demo cancelled by user.")
    env = BaseEnv(get_data_path, config=ENV_CONFIG)

    # env.reset(reset_joint_pose=False)
    # env.reset(target_pose_b=np.array([0.1, 0.4, 0.4, 0.5, 0.5, 0.5, 0.5]))

    env.reset(target_joint_6d=np.array([0, -1.2, 1.2, 0, 1.4, np.pi/2]))

    env.move_gripper(1)
    time.sleep(1)

    print(f"pose: {env.get_tcp_pose_base_state()}")

    if env is not None:
            env.close()
    if rclpy.ok():
        rclpy.shutdown()
    


if __name__ == "__main__":
    main()
