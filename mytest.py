import os, sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(PROJECT_ROOT)
get_data_path = os.path.join(WORKSPACE_ROOT, "rm75_act", "src", "useforRL")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if get_data_path not in sys.path:
    sys.path.insert(0, get_data_path)

from developsuit.utils.transform_utils import *
from developsuit.env.base_env import BaseEnv


def main():
    env_config = {
        "wrench_filter_period_sec": 0.005,
        "wrench_filter_cutoff_hz": 10.0,
        "base_pose": np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.70710678, 0.70710678],
            dtype=float,
        ),
    }
    env = BaseEnv(get_data_path, config=env_config)

    quat1 = np.array([0.24775988, -0.26235822, 0.65374565, -0.66513145])
    eul1, _ = quat2eul(quat1)
    print(eul1 / np.pi * 180)

    mat2 = rotx(0 / 180 * np.pi) @ roty( 90 / 180 * np.pi) @ rotz(180 / 180 * np.pi)
    quat2 = mat2quat(mat2)
    print(quat2)
    eul2, _ = quat2eul(quat2)
    print(eul2 / np.pi * 180)

    mat3 = rotx(0 / 180 * np.pi) @ roty( 90 / 180 * np.pi) @ rotz(-50 / 180 * np.pi)
    quat3 = mat2quat(mat3)
    print(quat3)
    eul3, _ = quat2eul(quat3)
    print(eul3 / np.pi * 180)

    pose_b1 = np.array([-0.057,  0.1,  0.667,  0.66446302, -0.24184476, -0.24184476, 0.66446302])
    pose_w1 = env.pose_base_to_world_wxyz(pose_b1)
    print(pose_w1)

    print(-0.019 * np.cos(40 / 180*np.pi) - 0.667, -0.019 * np.sin(40 / 180*np.pi) + 0.057)
    return


if __name__ == "__main__":
    main()
