"""
Utility functions of matrix and vector transformations.

NOTE: convention for quaternions is (w, x, y, z)
"""

import math as m
import math

import numpy as np


def _clip_unit_scalar(value):
    """将浮点数稳健裁剪到三角反函数允许的 [-1, 1] 区间。"""
    return float(np.clip(float(value), -1.0, 1.0))


def quat2eul(quat, mode="ZYX"):
    # eul为321,quat cos在前
    quat = quat.reshape([4])
    q0 = quat[0]
    q1 = quat[1]
    q2 = quat[2]
    q3 = quat[3]
    if mode == "ZYX":
        # 判断奇异情况
        sing_val = q0 * q2 - q1 * q3
        threshold = 0.5 - 1e-8
        if sing_val > threshold:
            # 奇异了
            rx = 0
            ry = math.pi / 2
            rz = -2 * math.atan2(q1, q0)
        elif sing_val < -threshold:
            rx = 0
            ry = -math.pi / 2
            rz = 2 * math.atan2(q1, q0)
        else:
            rx = math.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 ** 2 + q2 ** 2))
            ry = math.asin(_clip_unit_scalar(2 * (q0 * q2 - q1 * q3)))
            rz = math.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 ** 2 + q3 ** 2))
    elif mode == "XZY":
        rx = math.atan2(2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 ** 2 + q3 ** 2))
        ry = math.atan2(2 * (q1 * q3 + q0 * q2), 1 - 2 * (q2 ** 2 + q3 ** 2))
        rz = math.asin(_clip_unit_scalar(2 * (q0 * q3 - q1 * q2)))
    else:
        raise ValueError("quat2eul 给入未写欧拉角顺序，请对程序进行补充")

    eul = np.array([rx, ry, rz]).reshape([3, 1])

    return eul, mode


def mat2eul(mat, mode="ZYX"):
    mat = mat.reshape([3, 3])
    if mode=="ZYX":
        mat_02 = _clip_unit_scalar(mat[0, 2])
        if abs(1 - mat_02) < 1e-8:
            # 奇异
            ry = -m.pi/2
            rx = 0
            rz = m.atan2(-mat[1, 0], mat[1, 1])
        elif abs(1 + mat_02) < 1e-8:
            ry = m.pi/2
            rx = 0
            rz = m.atan2(-mat[1, 0], mat[1, 1])
        else:
            ry = m.asin(_clip_unit_scalar(-mat_02))
            crz = mat[0, 0] / m.cos(ry)
            srz = mat[0, 1] / m.cos(ry)
            crx = mat[2, 2] / m.cos(ry)
            srx = mat[1, 2] / m.cos(ry)
            rz = m.atan2(srz, crz)
            rx = m.atan2(srx, crx)
    else:
        raise ValueError("mat2eul 给入未写欧拉角顺序，请对程序进行补充")

    return np.array([rx, ry, rz]), mode


def mat2quat(mat, mode="ZYX"):
    if mode != "ZYX":
        raise ValueError("mat2quat 给入未写欧拉角顺序，请对程序进行补充")

    rx, ry, rz = mat2eul(mat, mode=mode)[0]
    cr = m.cos(rx / 2.0)
    sr = m.sin(rx / 2.0)
    cp = m.cos(ry / 2.0)
    sp = m.sin(ry / 2.0)
    cy = m.cos(rz / 2.0)
    sy = m.sin(rz / 2.0)

    quat = np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])
    quat /= np.linalg.norm(quat)
    if quat[0] < 0:
        quat = -quat

    return quat


def quat2mat_wxyz(quat, mode="ZYX"):
    """
    Quaternion (w, x, y, z) -> rotation matrix.

    The project currently uses the same rotation convention as the existing
    `quat2eul` / `rotx` / `roty` / `rotz` helpers, which means the final matrix
    should be constructed as `(Rx @ Ry @ Rz).T` for `ZYX`.
    """
    if mode != "ZYX":
        raise ValueError("quat2mat_wxyz 给入未写欧拉角顺序，请对程序进行补充")

    quat = np.asarray(quat, dtype=float).reshape(4)
    rx, ry, rz = quat2eul(quat, mode=mode)[0].reshape(3)
    return (rotx(float(rx)) @ roty(float(ry)) @ rotz(float(rz))).T


def quat2mat(quat, mode="ZYX"):
    """
    Quaternion (w, x, y, z) -> rotation matrix.

    保持与当前项目其余工具函数一致的四元数约定，作为 `quat2mat_wxyz`
    的兼容别名，方便旧代码直接 `from transform_utils import quat2mat`。
    """
    return quat2mat_wxyz(quat, mode=mode)


def mat2quat_wxyz(mat, mode="ZYX"):
    """
    Rotation matrix -> quaternion (w, x, y, z).

    This is the inverse of `quat2mat_wxyz` under the project's current
    convention.
    """
    if mode != "ZYX":
        raise ValueError("mat2quat_wxyz 给入未写欧拉角顺序，请对程序进行补充")

    mat = np.asarray(mat, dtype=float).reshape(3, 3)
    return mat2quat(mat.T, mode=mode)


def clip_q(q):
    return (q + math.pi) % (2 * math.pi) - math.pi


def rotx(angle):
    # angle = m.radians(angle)
    rotmat = np.array([[1, 0, 0],
                       [0, m.cos(angle), m.sin(angle)],
                       [0, -m.sin(angle), m.cos(angle)]])
    return rotmat


def roty(angle):
    # angle = m.radians(angle)
    rotmat = np.array([[m.cos(angle), 0, -m.sin(angle)],
                       [0, 1, 0],
                       [m.sin(angle), 0, m.cos(angle)]])
    return rotmat


def rotz(angle):
    # angle = m.radians(angle)
    rotmat = np.array([[m.cos(angle), m.sin(angle), 0],
                       [-m.sin(angle), m.cos(angle), 0],
                       [0, 0, 1]])
    return rotmat
