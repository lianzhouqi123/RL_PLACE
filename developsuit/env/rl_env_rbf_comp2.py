from __future__ import annotations

from collections import deque
import csv
from pathlib import Path
import threading
import time

import numpy as np

from developsuit.controllers import (
    CartesianAdmittanceController,
    OnlineAdmittanceResidualOptimizer,
)
from developsuit.utils.transform_utils import mat2eul, mat2quat_wxyz, quat2mat_wxyz

from .base_env import BaseEnv, _translate_pose_along_local_z_wxyz


def _normalize_quat_wxyz(quat) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    quat_norm = float(np.linalg.norm(quat))
    if np.isclose(quat_norm, 0.0):
        raise ValueError("Quaternion norm must be non-zero.")

    quat = quat / quat_norm
    if quat[0] < 0.0:
        quat = -quat
    return quat


def _rotvec_to_quat_wxyz(rotvec) -> np.ndarray:
    rotvec = np.asarray(rotvec, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(rotvec))
    if np.isclose(angle, 0.0):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    axis = rotvec / angle
    half_angle = 0.5 * angle
    sin_half = np.sin(half_angle)
    quat = np.array(
        [
            np.cos(half_angle),
            axis[0] * sin_half,
            axis[1] * sin_half,
            axis[2] * sin_half,
        ],
        dtype=np.float64,
    )
    return _normalize_quat_wxyz(quat)


def _quat_wxyz_to_rotvec(quat) -> np.ndarray:
    quat = _normalize_quat_wxyz(quat)
    xyz = quat[1:]
    xyz_norm = float(np.linalg.norm(xyz))
    if np.isclose(xyz_norm, 0.0):
        return np.zeros(3, dtype=np.float64)

    angle = 2.0 * np.arctan2(xyz_norm, quat[0])
    axis = xyz / xyz_norm
    return axis * angle


def _pose_wxyz_to_state(pose_wxyz) -> np.ndarray:
    pose_wxyz = np.asarray(pose_wxyz, dtype=np.float64).reshape(7)
    state = np.empty(6, dtype=np.float64)
    state[:3] = pose_wxyz[:3]
    state[3:] = _quat_wxyz_to_rotvec(pose_wxyz[3:])
    return state


def _state_to_pose_wxyz(state) -> np.ndarray:
    state = np.asarray(state, dtype=np.float64).reshape(6)
    pose = np.empty(7, dtype=np.float64)
    pose[:3] = state[:3]
    pose[3:] = _rotvec_to_quat_wxyz(state[3:])
    return pose


def _rotate_vec_to_local(rot_world_from_local, vec_world) -> np.ndarray:
    rot_world_from_local = np.asarray(
        rot_world_from_local,
        dtype=np.float64,
    ).reshape(3, 3)
    vec_world = np.asarray(vec_world, dtype=np.float64).reshape(3)
    return rot_world_from_local.T @ vec_world


def _rotate_vec_to_world(rot_world_from_local, vec_local) -> np.ndarray:
    rot_world_from_local = np.asarray(
        rot_world_from_local,
        dtype=np.float64,
    ).reshape(3, 3)
    vec_local = np.asarray(vec_local, dtype=np.float64).reshape(3)
    return rot_world_from_local @ vec_local


def _rotate_spatial_to_local(rot_world_from_local, spatial_world) -> np.ndarray:
    spatial_world = np.asarray(spatial_world, dtype=np.float64).reshape(6)
    spatial_local = np.empty(6, dtype=np.float64)
    spatial_local[:3] = _rotate_vec_to_local(
        rot_world_from_local,
        spatial_world[:3],
    )
    spatial_local[3:] = _rotate_vec_to_local(
        rot_world_from_local,
        spatial_world[3:],
    )
    return spatial_local


def _rotate_spatial_to_world(rot_world_from_local, spatial_local) -> np.ndarray:
    spatial_local = np.asarray(spatial_local, dtype=np.float64).reshape(6)
    spatial_world = np.empty(6, dtype=np.float64)
    spatial_world[:3] = _rotate_vec_to_world(
        rot_world_from_local,
        spatial_local[:3],
    )
    spatial_world[3:] = _rotate_vec_to_world(
        rot_world_from_local,
        spatial_local[3:],
    )
    return spatial_world


def _relative_pose_wxyz_to_current_local_state(
    current_pose_wxyz,
    reference_pose_wxyz,
) -> np.ndarray:
    """
    将当前位姿表示成“相对于参考位姿”的 6 维状态，并表达在当前局部系下。

    这里对齐 `env_warp_fc_tcnhf2.py` 的观测语义：
    - 前 3 维：`current_pos - reference_pos`，再旋转到当前 EEF 局部系
    - 后 3 维：`R_ref^T @ R_cur` 的欧拉角误差，再按训练环境同样方式
      旋转到当前 EEF 局部系
    """
    current_pose_wxyz = np.asarray(current_pose_wxyz, dtype=np.float64).reshape(7)
    reference_pose_wxyz = np.asarray(reference_pose_wxyz, dtype=np.float64).reshape(7)

    rot_cur = quat2mat_wxyz(current_pose_wxyz[3:])
    pos_err_world = current_pose_wxyz[:3] - reference_pose_wxyz[:3]
    pos_err_local = _rotate_vec_to_local(rot_cur, pos_err_world)

    rot_ref = quat2mat_wxyz(reference_pose_wxyz[3:])
    rot_err = rot_ref.T @ rot_cur
    euler_err, _ = mat2eul(rot_err)
    euler_err_local = _rotate_vec_to_local(rot_cur, euler_err)

    state = np.empty(6, dtype=np.float64)
    state[:3] = pos_err_local
    state[3:] = np.asarray(euler_err_local, dtype=np.float64).reshape(3)
    return state


def _parse_optional_positive_float(value, name: str) -> float | None:
    if value is None:
        return None

    parsed = float(value)
    if parsed <= 0.0:
        raise ValueError(f"`{name}` must be positive when provided.")
    return parsed


def _parse_nonnegative_float(value, name: str) -> float:
    parsed = float(value)
    if parsed < 0.0:
        raise ValueError(f"`{name}` must be non-negative, got {parsed}.")
    return parsed


def _parse_nonnegative_vector(value, name: str, size: int) -> np.ndarray:
    parsed = np.asarray(value, dtype=np.float64)
    if parsed.ndim == 0:
        parsed = np.full(size, float(parsed), dtype=np.float64)
    else:
        parsed = parsed.reshape(-1)
        if parsed.size != size:
            raise ValueError(
                f"`{name}` must have exactly {size} elements, got {parsed.size}."
            )
    if np.any(parsed < 0.0):
        raise ValueError(f"`{name}` must be non-negative, got {parsed}.")
    return parsed


def _parse_execution_error_compensation_vector(value, name: str) -> np.ndarray:
    parsed = np.asarray(value, dtype=np.float64)
    if parsed.ndim == 0:
        parsed = np.full(6, float(parsed), dtype=np.float64)
    else:
        parsed = parsed.reshape(-1)
        if parsed.size == 3:
            parsed = np.concatenate(
                [parsed, np.zeros(3, dtype=np.float64)],
                axis=0,
            )
        elif parsed.size != 6:
            raise ValueError(
                f"`{name}` must have exactly 3 or 6 elements, got {parsed.size}."
            )
    if np.any(parsed < 0.0):
        raise ValueError(f"`{name}` must be non-negative, got {parsed}.")
    return parsed


def _parse_rbf_matrix(
    value,
    *,
    name: str,
    cols: int,
    allow_empty: bool = True,
    positive: bool = False,
) -> np.ndarray:
    parsed = np.asarray(value, dtype=np.float64)
    if parsed.size == 0:
        if not allow_empty:
            raise ValueError(f"`{name}` must not be empty.")
        return np.zeros((0, cols), dtype=np.float64)

    if parsed.ndim == 1:
        if parsed.size != cols:
            raise ValueError(
                f"`{name}` must have shape [N, {cols}], got flat vector with "
                f"{parsed.size} elements."
            )
        parsed = parsed.reshape(1, cols)
    else:
        parsed = parsed.reshape(-1, cols)

    if positive and np.any(parsed <= 0.0):
        raise ValueError(f"`{name}` must be strictly positive, got {parsed}.")
    return parsed


class _RBFAdmittanceCompensator:
    """
    Direct residual adapter:
    `[wrench, desired_twist - actual_twist] -> z -> psi(z) -> theta_residual -> (K, D)`.

    The RBF output is applied as a residual on top of the current nominal
    admittance from the RL policy. It is not accumulated across control ticks.

    The internal parameter vector follows the order:
    `[Kx, Ky, Kz, Krx, Kry, Krz, Dx, Dy, Dz, Drx, Dry, Drz,
    dxd_x, dxd_y, dxd_z, dxd_rx, dxd_ry, dxd_rz]`.
    """

    PARAMETER_NAMES = (
        "kx",
        "ky",
        "kz",
        "krx",
        "kry",
        "krz",
        "dx",
        "dy",
        "dz",
        "drx",
        "dry",
        "drz",
        "dxd_x",
        "dxd_y",
        "dxd_z",
        "dxd_rx",
        "dxd_ry",
        "dxd_rz",
    )
    PARAMETER_INDEX = {
        name: idx for idx, name in enumerate(PARAMETER_NAMES)
    }
    FEATURE_MODE_WEIGHTED_SUM_6D = "weighted_sum_6d"
    FEATURE_MODE_EXPANDED_12D = "expanded_wrench_velocity_error_12d"
    FEATURE_MODE_WINDOWED_5X12D = "windowed_wrench_velocity_error_5x12d"
    FEATURE_MODE_WINDOWED_FORCE_5X6D = "windowed_wrench_only_5x6d"
    FEATURE_DIM_BY_MODE = {
        FEATURE_MODE_WEIGHTED_SUM_6D: 6,
        FEATURE_MODE_EXPANDED_12D: 12,
        FEATURE_MODE_WINDOWED_5X12D: 60,
        FEATURE_MODE_WINDOWED_FORCE_5X6D: 30,
    }

    def __init__(self, config, *, default_kd, default_dd) -> None:
        config = {} if config is None else dict(config)
        self.enabled = bool(config.get("enabled", False))
        self.apply_to_control = bool(config.get("apply_to_control", True))
        self.feature_mode = str(
            config.get("feature_mode", self.FEATURE_MODE_EXPANDED_12D)
        ).strip().lower()
        if self.feature_mode not in self.FEATURE_DIM_BY_MODE:
            raise ValueError(
                "`rbf_admittance_compensation.feature_mode` must be one of "
                f"{sorted(self.FEATURE_DIM_BY_MODE)}, got {self.feature_mode!r}."
            )
        self.feature_dim = int(self.FEATURE_DIM_BY_MODE[self.feature_mode])
        self.feature_scales = _parse_nonnegative_vector(
            config.get("feature_scales", np.ones(self.feature_dim, dtype=np.float64)),
            "rbf_admittance_compensation.feature_scales",
            self.feature_dim,
        )
        self.feature_scales = np.maximum(self.feature_scales, 1e-9)
        self.window_feature_frame_dim = (
            6
            if self.feature_mode == self.FEATURE_MODE_WINDOWED_FORCE_5X6D
            else 12
        )
        self.feature_window_size = int(config.get("feature_window_size", 5))
        if self.feature_window_size <= 0:
            raise ValueError("`rbf_admittance_compensation.feature_window_size` must be positive.")
        if self.feature_mode in {
            self.FEATURE_MODE_WINDOWED_5X12D,
            self.FEATURE_MODE_WINDOWED_FORCE_5X6D,
        }:
            expected_dim = self.feature_window_size * self.window_feature_frame_dim
            if self.feature_dim != expected_dim:
                raise ValueError(
                    f"`{self.feature_mode}` expects feature_window_size * "
                    f"{self.window_feature_frame_dim} == feature_dim, got "
                    f"{self.feature_window_size} * {self.window_feature_frame_dim} "
                    f"!= {self.feature_dim}."
                )
        self.feature_sample_period_sec = _parse_nonnegative_float(
            config.get("feature_sample_period_sec", 0.005),
            "rbf_admittance_compensation.feature_sample_period_sec",
        )
        self.residual_update_period_sec = _parse_nonnegative_float(
            config.get("residual_update_period_sec", 0.025),
            "rbf_admittance_compensation.residual_update_period_sec",
        )
        self.min_contact_age_for_rbf_sec = _parse_nonnegative_float(
            config.get("min_contact_age_for_rbf_sec", 0.025),
            "rbf_admittance_compensation.min_contact_age_for_rbf_sec",
        )
        self.feature_window_frames: list[np.ndarray] = []
        self.feature_sample_elapsed_sec = 0.0
        self.residual_update_elapsed_sec = 0.0
        self.contact_age_sec = 0.0
        self.normalize_basis = bool(config.get("normalize_basis", True))
        self.regress_to_nominal_when_inactive = bool(
            config.get("regress_to_nominal_when_inactive", True)
        )
        self.force_weights = _parse_nonnegative_vector(
            config.get("feature_force_weights", [1.0, 1.0, 1.0]),
            "rbf_admittance_compensation.feature_force_weights",
            3,
        )
        self.velocity_weights = _parse_nonnegative_vector(
            config.get("feature_velocity_weights", [1.0, 1.0, 1.0]),
            "rbf_admittance_compensation.feature_velocity_weights",
            3,
        )
        self.torque_weights = _parse_nonnegative_vector(
            config.get("feature_torque_weights", [1.0, 1.0, 1.0]),
            "rbf_admittance_compensation.feature_torque_weights",
            3,
        )
        self.angular_velocity_weights = _parse_nonnegative_vector(
            config.get("feature_angular_velocity_weights", [1.0, 1.0, 1.0]),
            "rbf_admittance_compensation.feature_angular_velocity_weights",
            3,
        )
        legacy_force_threshold = _parse_nonnegative_float(
            config.get("contact_force_norm_threshold", 0.0),
            "rbf_admittance_compensation.contact_force_norm_threshold",
        )
        legacy_torque_threshold = _parse_nonnegative_float(
            config.get("contact_torque_norm_threshold", 0.0),
            "rbf_admittance_compensation.contact_torque_norm_threshold",
        )
        legacy_feature_threshold = _parse_nonnegative_float(
            config.get("contact_feature_norm_threshold", 0.0),
            "rbf_admittance_compensation.contact_feature_norm_threshold",
        )
        self.contact_force_enter_norm_threshold = _parse_nonnegative_float(
            config.get("contact_force_enter_norm_threshold", legacy_force_threshold),
            "rbf_admittance_compensation.contact_force_enter_norm_threshold",
        )
        self.contact_torque_enter_norm_threshold = _parse_nonnegative_float(
            config.get("contact_torque_enter_norm_threshold", legacy_torque_threshold),
            "rbf_admittance_compensation.contact_torque_enter_norm_threshold",
        )
        self.contact_feature_enter_norm_threshold = _parse_nonnegative_float(
            config.get("contact_feature_enter_norm_threshold", legacy_feature_threshold),
            "rbf_admittance_compensation.contact_feature_enter_norm_threshold",
        )
        self.contact_force_exit_norm_threshold = _parse_nonnegative_float(
            config.get(
                "contact_force_exit_norm_threshold",
                self.contact_force_enter_norm_threshold * 0.7,
            ),
            "rbf_admittance_compensation.contact_force_exit_norm_threshold",
        )
        self.contact_torque_exit_norm_threshold = _parse_nonnegative_float(
            config.get(
                "contact_torque_exit_norm_threshold",
                self.contact_torque_enter_norm_threshold * 0.7,
            ),
            "rbf_admittance_compensation.contact_torque_exit_norm_threshold",
        )
        self.contact_feature_exit_norm_threshold = _parse_nonnegative_float(
            config.get(
                "contact_feature_exit_norm_threshold",
                self.contact_feature_enter_norm_threshold * 0.7,
            ),
            "rbf_admittance_compensation.contact_feature_exit_norm_threshold",
        )
        self.contact_enter_count_threshold = int(
            config.get("contact_enter_count_threshold", 3)
        )
        if self.contact_enter_count_threshold <= 0:
            raise ValueError(
                "`rbf_admittance_compensation.contact_enter_count_threshold` "
                "must be positive."
            )
        self.contact_exit_count_threshold = int(
            config.get("contact_exit_count_threshold", 8)
        )
        if self.contact_exit_count_threshold <= 0:
            raise ValueError(
                "`rbf_admittance_compensation.contact_exit_count_threshold` "
                "must be positive."
            )
        self.contact_hold_time_sec = _parse_nonnegative_float(
            config.get("contact_hold_time_sec", 0.08),
            "rbf_admittance_compensation.contact_hold_time_sec",
        )
        if (
            self.contact_force_exit_norm_threshold > self.contact_force_enter_norm_threshold
            and self.contact_force_enter_norm_threshold > 0.0
        ):
            raise ValueError(
                "`contact_force_exit_norm_threshold` must be <= enter threshold."
            )
        if (
            self.contact_torque_exit_norm_threshold
            > self.contact_torque_enter_norm_threshold
            and self.contact_torque_enter_norm_threshold > 0.0
        ):
            raise ValueError(
                "`contact_torque_exit_norm_threshold` must be <= enter threshold."
            )
        if (
            self.contact_feature_exit_norm_threshold
            > self.contact_feature_enter_norm_threshold
            and self.contact_feature_enter_norm_threshold > 0.0
        ):
            raise ValueError(
                "`contact_feature_exit_norm_threshold` must be <= enter threshold."
            )
        self.contact_state_active = False
        self.contact_enter_counter = 0
        self.contact_exit_counter = 0
        self.contact_hold_timer_sec = 0.0
        self.parameter_indices = self._parse_parameter_indices(
            config.get("parameter_names", []),
        )
        self.parameter_dim = len(self.parameter_indices)
        self.selected_parameter_names = [
            self.PARAMETER_NAMES[idx] for idx in self.parameter_indices
        ]
        self.held_delta_theta_raw = np.zeros(self.parameter_dim, dtype=np.float64)
        self.has_held_delta_theta = False

        self.centers = _parse_rbf_matrix(
            config.get("centers", []),
            name="rbf_admittance_compensation.centers",
            cols=self.feature_dim,
        )
        if self.centers.shape[0] > 0:
            default_widths = np.ones_like(self.centers, dtype=np.float64)
        else:
            default_widths = np.zeros((0, self.feature_dim), dtype=np.float64)
        self.widths = _parse_rbf_matrix(
            config.get("widths", default_widths),
            name="rbf_admittance_compensation.widths",
            cols=self.feature_dim,
            positive=True,
        )
        if self.widths.shape != self.centers.shape:
            raise ValueError(
                "`rbf_admittance_compensation.widths` must have the same shape as "
                "`rbf_admittance_compensation.centers`."
            )
        self.num_basis = int(self.centers.shape[0])

        weight_value = config.get(
            "weights",
            np.zeros((self.num_basis, self.parameter_dim), dtype=np.float64),
        )
        self.weights = np.asarray(weight_value, dtype=np.float64)
        if self.weights.size == 0:
            self.weights = np.zeros(
                (self.num_basis, self.parameter_dim),
                dtype=np.float64,
            )
        else:
            self.weights = self.weights.reshape(self.num_basis, self.parameter_dim)

        self.gamma = self._parse_selected_vector(
            config.get("gamma", np.ones(self.parameter_dim, dtype=np.float64)),
            name="rbf_admittance_compensation.gamma",
        )
        self.regression_lambda = self._parse_selected_vector(
            config.get(
                "lambda",
                np.zeros(self.parameter_dim, dtype=np.float64),
            ),
            name="rbf_admittance_compensation.lambda",
        )
        self.inactive_regression_lambda = self._parse_selected_vector(
            config.get("inactive_lambda", self.regression_lambda),
            name="rbf_admittance_compensation.inactive_lambda",
        )
        self.delta_max = self._parse_selected_vector(
            config.get(
                "delta_max",
                np.full(self.parameter_dim, np.inf, dtype=np.float64),
            ),
            name="rbf_admittance_compensation.delta_max",
        )
        self.theta_min = self._parse_selected_theta_bounds(
            config.get("theta_min", None),
            name="rbf_admittance_compensation.theta_min",
            default_kd=default_kd,
            default_dd=default_dd,
            lower=True,
        )
        self.theta_max = self._parse_selected_theta_bounds(
            config.get("theta_max", None),
            name="rbf_admittance_compensation.theta_max",
            default_kd=default_kd,
            default_dd=default_dd,
            lower=False,
        )
        if np.any(self.theta_min > self.theta_max):
            raise ValueError(
                "`rbf_admittance_compensation.theta_min` must be <= theta_max."
            )

        self.theta_selected = np.zeros(self.parameter_dim, dtype=np.float64)
        self.last_info = self._build_info(
            contact_active=False,
            z_raw=np.zeros(self.feature_dim, dtype=np.float64),
            z_normalized=np.zeros(self.feature_dim, dtype=np.float64),
            psi=np.zeros(self.num_basis, dtype=np.float64),
            phi=np.zeros(self.parameter_dim, dtype=np.float64),
            theta_base_selected=np.zeros(self.parameter_dim, dtype=np.float64),
            delta_theta_raw=np.zeros(self.parameter_dim, dtype=np.float64),
            delta_theta=np.zeros(self.parameter_dim, dtype=np.float64),
            theta_selected=np.zeros(self.parameter_dim, dtype=np.float64),
            velocity_error_local=np.zeros(6, dtype=np.float64),
            actual_twist_local=np.zeros(6, dtype=np.float64),
            desired_twist_local=np.zeros(6, dtype=np.float64),
            wrench_local=np.zeros(6, dtype=np.float64),
            k_base=np.asarray(default_kd, dtype=np.float64).reshape(6),
            d_base=np.asarray(default_dd, dtype=np.float64).reshape(6),
            k_applied=np.asarray(default_kd, dtype=np.float64).reshape(6),
            d_applied=np.asarray(default_dd, dtype=np.float64).reshape(6),
            contact_metrics=self._empty_contact_metrics(),
            dxd_correction_local=np.zeros(6, dtype=np.float64),
        )

    @classmethod
    def _parse_parameter_indices(cls, value) -> list[int]:
        if value is None:
            return []
        if isinstance(value, (str, int, np.integer)):
            raw_values = [value]
        else:
            raw_values = list(value)

        indices: list[int] = []
        for item in raw_values:
            if isinstance(item, (int, np.integer)):
                idx = int(item)
                if idx < 0 or idx >= len(cls.PARAMETER_NAMES):
                    raise ValueError(
                        "RBF parameter index must be within [0, 17], "
                        f"got {idx}."
                    )
            else:
                key = str(item).strip().lower()
                if key not in cls.PARAMETER_INDEX:
                    raise ValueError(
                        "Unknown RBF parameter name "
                        f"{item!r}. Supported names: {cls.PARAMETER_NAMES}."
                    )
                idx = cls.PARAMETER_INDEX[key]
            if idx not in indices:
                indices.append(idx)
        return indices

    def _parse_selected_vector(self, value, *, name: str) -> np.ndarray:
        if self.parameter_dim == 0:
            return np.zeros(0, dtype=np.float64)
        return _parse_nonnegative_vector(value, name, self.parameter_dim)

    def _selected_dxd_mask(self) -> np.ndarray:
        return np.asarray(
            [idx >= 12 for idx in self.parameter_indices],
            dtype=bool,
        )

    @staticmethod
    def _parse_signed_vector(value, *, name: str, size: int) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size == 1:
            arr = np.full(size, float(arr[0]), dtype=np.float64)
        if arr.size != size:
            raise ValueError(f"`{name}` must have length 1 or {size}, got {arr.size}.")
        if np.any(~np.isfinite(arr)):
            raise ValueError(f"`{name}` must be finite.")
        return arr

    def _default_theta_bounds(self, *, default_kd, default_dd, lower: bool) -> np.ndarray:
        default_theta_full = np.concatenate(
            [
                np.asarray(default_kd, dtype=np.float64).reshape(6),
                np.asarray(default_dd, dtype=np.float64).reshape(6),
                np.zeros(6, dtype=np.float64),
            ],
            axis=0,
        )
        if lower:
            floor = np.array(
                [1e-3] * 6 + [1e-3] * 6 + [-0.03] * 3 + [-0.20] * 3,
                dtype=np.float64,
            )
            default_bound = np.maximum(default_theta_full * 0.25, floor)
            default_bound[12:] = floor[12:]
        else:
            ceil = np.array(
                [2000.0] * 6 + [4000.0] * 6 + [0.03] * 3 + [0.20] * 3,
                dtype=np.float64,
            )
            default_bound = np.minimum(
                np.maximum(default_theta_full * 4.0, default_theta_full + 1.0),
                ceil,
            )
            default_bound[12:] = ceil[12:]
        return default_bound[self.parameter_indices]

    def _parse_selected_theta_bounds(
        self,
        value,
        *,
        name: str,
        default_kd,
        default_dd,
        lower: bool,
    ) -> np.ndarray:
        if self.parameter_dim == 0:
            return np.zeros(0, dtype=np.float64)
        if value is None:
            return self._default_theta_bounds(
                default_kd=default_kd,
                default_dd=default_dd,
                lower=lower,
            )
        value_arr = self._parse_signed_vector(value, name=name, size=self.parameter_dim)
        dxd_mask = self._selected_dxd_mask()
        if np.any(~dxd_mask & (value_arr < 0.0)):
            raise ValueError(f"`{name}` must be non-negative for K/D parameters.")
        return value_arr

    def reset(self, *, nominal_k, nominal_d) -> None:
        theta_base_full = self._compose_full_theta(nominal_k=nominal_k, nominal_d=nominal_d)
        self.theta_selected = theta_base_full[self.parameter_indices].copy()
        self.contact_state_active = False
        self.contact_enter_counter = 0
        self.contact_exit_counter = 0
        self.contact_hold_timer_sec = 0.0
        self.feature_window_frames.clear()
        self.feature_sample_elapsed_sec = 0.0
        self.residual_update_elapsed_sec = 0.0
        self.contact_age_sec = 0.0
        self.held_delta_theta_raw = np.zeros(self.parameter_dim, dtype=np.float64)
        self.has_held_delta_theta = False
        self.last_info = self._build_info(
            contact_active=False,
            contact_metrics=self._empty_contact_metrics(),
            z_raw=np.zeros(self.feature_dim, dtype=np.float64),
            z_normalized=np.zeros(self.feature_dim, dtype=np.float64),
            psi=np.zeros(self.num_basis, dtype=np.float64),
            phi=np.zeros(self.parameter_dim, dtype=np.float64),
            theta_base_selected=self.theta_selected.copy(),
            delta_theta_raw=np.zeros(self.parameter_dim, dtype=np.float64),
            delta_theta=np.zeros(self.parameter_dim, dtype=np.float64),
            theta_selected=self.theta_selected.copy(),
            velocity_error_local=np.zeros(6, dtype=np.float64),
            actual_twist_local=np.zeros(6, dtype=np.float64),
            desired_twist_local=np.zeros(6, dtype=np.float64),
            wrench_local=np.zeros(6, dtype=np.float64),
            k_base=np.asarray(nominal_k, dtype=np.float64).reshape(6),
            d_base=np.asarray(nominal_d, dtype=np.float64).reshape(6),
            k_applied=np.asarray(nominal_k, dtype=np.float64).reshape(6),
            d_applied=np.asarray(nominal_d, dtype=np.float64).reshape(6),
            dxd_correction_local=np.zeros(6, dtype=np.float64),
        )

    def _compose_full_theta(self, *, nominal_k, nominal_d) -> np.ndarray:
        nominal_k = np.asarray(nominal_k, dtype=np.float64).reshape(6)
        nominal_d = np.asarray(nominal_d, dtype=np.float64).reshape(6)
        return np.concatenate(
            [nominal_k, nominal_d, np.zeros(6, dtype=np.float64)],
            axis=0,
        )

    def _compute_single_frame_feature_raw(
        self,
        *,
        wrench_local: np.ndarray,
        velocity_error_local: np.ndarray,
    ) -> np.ndarray:
        wrench_local = np.asarray(wrench_local, dtype=np.float64).reshape(6)
        velocity_error_local = np.asarray(
            velocity_error_local,
            dtype=np.float64,
        ).reshape(6)
        return np.concatenate(
            [
                np.abs(wrench_local),
                np.abs(velocity_error_local),
            ],
            axis=0,
        ).astype(np.float64, copy=False)

    def _compute_window_feature_frame_raw(
        self,
        *,
        wrench_local: np.ndarray,
        velocity_error_local: np.ndarray,
    ) -> np.ndarray:
        full_frame = self._compute_single_frame_feature_raw(
            wrench_local=wrench_local,
            velocity_error_local=velocity_error_local,
        )
        if self.feature_mode == self.FEATURE_MODE_WINDOWED_FORCE_5X6D:
            return full_frame[:6].copy()
        return full_frame

    def _clear_windowed_feature_state(self) -> None:
        self.feature_window_frames.clear()
        self.feature_sample_elapsed_sec = 0.0
        self.residual_update_elapsed_sec = 0.0
        self.contact_age_sec = 0.0
        self.held_delta_theta_raw = np.zeros(self.parameter_dim, dtype=np.float64)
        self.has_held_delta_theta = False

    def _append_window_feature_frame(self, frame: np.ndarray) -> None:
        frame = np.asarray(frame, dtype=np.float64).reshape(self.window_feature_frame_dim)
        self.feature_window_frames.append(frame.copy())
        overflow = len(self.feature_window_frames) - int(self.feature_window_size)
        if overflow > 0:
            del self.feature_window_frames[:overflow]

    def _window_feature_ready(self) -> bool:
        return (
            self.feature_mode
            in {
                self.FEATURE_MODE_WINDOWED_5X12D,
                self.FEATURE_MODE_WINDOWED_FORCE_5X6D,
            }
            and len(self.feature_window_frames) >= int(self.feature_window_size)
            and self.contact_age_sec >= self.min_contact_age_for_rbf_sec
        )

    def _build_window_feature_raw(self, current_frame: np.ndarray) -> np.ndarray:
        current_frame = np.asarray(
            current_frame,
            dtype=np.float64,
        ).reshape(self.window_feature_frame_dim)
        frames = list(self.feature_window_frames)
        if not frames:
            frames = [current_frame.copy()]
        while len(frames) < int(self.feature_window_size):
            frames.insert(0, frames[0].copy())
        frames = frames[-int(self.feature_window_size):]
        return np.concatenate(frames, axis=0).astype(np.float64, copy=False)

    def _compute_features(
        self,
        *,
        desired_twist_local,
        actual_twist_local,
        wrench_local,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        desired_twist_local = np.asarray(
            desired_twist_local,
            dtype=np.float64,
        ).reshape(6)
        actual_twist_local = np.asarray(
            actual_twist_local,
            dtype=np.float64,
        ).reshape(6)
        wrench_local = np.asarray(wrench_local, dtype=np.float64).reshape(6)
        velocity_error_local = desired_twist_local - actual_twist_local
        if self.feature_mode == self.FEATURE_MODE_WEIGHTED_SUM_6D:
            z_raw = np.empty(self.feature_dim, dtype=np.float64)
            z_raw[:3] = (
                self.force_weights * np.abs(wrench_local[:3])
                + self.velocity_weights * np.abs(velocity_error_local[:3])
            )
            z_raw[3:] = (
                self.torque_weights * np.abs(wrench_local[3:])
                + self.angular_velocity_weights * np.abs(velocity_error_local[3:])
            )
        elif self.feature_mode in {
            self.FEATURE_MODE_WINDOWED_5X12D,
            self.FEATURE_MODE_WINDOWED_FORCE_5X6D,
        }:
            z_raw = self._build_window_feature_raw(
                self._compute_window_feature_frame_raw(
                    wrench_local=wrench_local,
                    velocity_error_local=velocity_error_local,
                )
            )
        else:
            z_raw = self._compute_single_frame_feature_raw(
                wrench_local=wrench_local,
                velocity_error_local=velocity_error_local,
            )
        z_normalized = z_raw / self.feature_scales
        return z_raw, z_normalized, velocity_error_local

    def _empty_contact_metrics(self) -> dict:
        return {
            "force_norm": 0.0,
            "torque_norm": 0.0,
            "feature_norm": 0.0,
            "enter_condition_met": False,
            "exit_condition_met": False,
            "state_active": False,
            "enter_counter": 0,
            "exit_counter": 0,
            "hold_timer_sec": 0.0,
        }

    def _compute_contact_metrics(self, *, wrench_local, z_raw) -> dict:
        force_norm = float(np.linalg.norm(np.asarray(wrench_local, dtype=np.float64)[:3]))
        torque_norm = float(np.linalg.norm(np.asarray(wrench_local, dtype=np.float64)[3:]))
        feature_norm = float(np.linalg.norm(np.asarray(z_raw, dtype=np.float64)))
        return {
            "force_norm": force_norm,
            "torque_norm": torque_norm,
            "feature_norm": feature_norm,
        }

    def _contact_thresholds_disabled(self) -> bool:
        if (
            self.contact_force_enter_norm_threshold <= 0.0
            and self.contact_torque_enter_norm_threshold <= 0.0
            and self.contact_feature_enter_norm_threshold <= 0.0
        ):
            return True
        return False

    @staticmethod
    def _any_metric_above_threshold(metrics: dict, *, force_threshold, torque_threshold, feature_threshold) -> bool:
        checks = []
        if force_threshold > 0.0:
            checks.append(metrics["force_norm"] >= float(force_threshold))
        if torque_threshold > 0.0:
            checks.append(metrics["torque_norm"] >= float(torque_threshold))
        if feature_threshold > 0.0:
            checks.append(metrics["feature_norm"] >= float(feature_threshold))
        return bool(any(checks)) if checks else True

    @staticmethod
    def _all_metrics_below_threshold(metrics: dict, *, force_threshold, torque_threshold, feature_threshold) -> bool:
        checks = []
        if force_threshold > 0.0:
            checks.append(metrics["force_norm"] <= float(force_threshold))
        if torque_threshold > 0.0:
            checks.append(metrics["torque_norm"] <= float(torque_threshold))
        if feature_threshold > 0.0:
            checks.append(metrics["feature_norm"] <= float(feature_threshold))
        return bool(all(checks)) if checks else False

    def _update_contact_state(self, *, wrench_local, z_raw, control_dt: float | None) -> tuple[bool, dict]:
        metrics = self._compute_contact_metrics(wrench_local=wrench_local, z_raw=z_raw)
        if self._contact_thresholds_disabled():
            self.contact_state_active = True
            self.contact_enter_counter = 0
            self.contact_exit_counter = 0
            self.contact_hold_timer_sec = 0.0
            metrics.update(
                {
                    "enter_condition_met": True,
                    "exit_condition_met": False,
                    "state_active": True,
                    "enter_counter": self.contact_enter_counter,
                    "exit_counter": self.contact_exit_counter,
                    "hold_timer_sec": self.contact_hold_timer_sec,
                }
            )
            return True, metrics

        enter_condition_met = self._any_metric_above_threshold(
            metrics,
            force_threshold=self.contact_force_enter_norm_threshold,
            torque_threshold=self.contact_torque_enter_norm_threshold,
            feature_threshold=self.contact_feature_enter_norm_threshold,
        )
        exit_condition_met = self._all_metrics_below_threshold(
            metrics,
            force_threshold=self.contact_force_exit_norm_threshold,
            torque_threshold=self.contact_torque_exit_norm_threshold,
            feature_threshold=self.contact_feature_exit_norm_threshold,
        )

        dt_sec = 0.0 if control_dt is None else max(float(control_dt), 0.0)
        if not self.contact_state_active:
            self.contact_exit_counter = 0
            self.contact_hold_timer_sec = 0.0
            if enter_condition_met:
                self.contact_enter_counter += 1
            else:
                self.contact_enter_counter = 0
            if self.contact_enter_counter >= self.contact_enter_count_threshold:
                self.contact_state_active = True
                self.contact_enter_counter = 0
                self.contact_exit_counter = 0
                self.contact_hold_timer_sec = self.contact_hold_time_sec
        else:
            self.contact_enter_counter = 0
            if enter_condition_met:
                self.contact_hold_timer_sec = self.contact_hold_time_sec
            else:
                self.contact_hold_timer_sec = max(0.0, self.contact_hold_timer_sec - dt_sec)

            if self.contact_hold_timer_sec > 1e-9:
                self.contact_exit_counter = 0
            else:
                if exit_condition_met:
                    self.contact_exit_counter += 1
                else:
                    self.contact_exit_counter = 0
                if self.contact_exit_counter >= self.contact_exit_count_threshold:
                    self.contact_state_active = False
                    self.contact_exit_counter = 0
                    self.contact_hold_timer_sec = 0.0

        metrics.update(
            {
                "enter_condition_met": bool(enter_condition_met),
                "exit_condition_met": bool(exit_condition_met),
                "state_active": bool(self.contact_state_active),
                "enter_counter": int(self.contact_enter_counter),
                "exit_counter": int(self.contact_exit_counter),
                "hold_timer_sec": float(self.contact_hold_timer_sec),
            }
        )
        return bool(self.contact_state_active), metrics

    def _compute_psi(self, z: np.ndarray) -> np.ndarray:
        if self.num_basis == 0:
            return np.zeros(0, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64).reshape(1, self.feature_dim)
        scaled_delta = (z - self.centers) / self.widths
        sq_mahalanobis = np.sum(scaled_delta * scaled_delta, axis=1)
        psi = np.exp(-0.5 * sq_mahalanobis)
        if self.normalize_basis:
            psi_sum = float(np.sum(psi))
            if psi_sum > 1e-12:
                psi = psi / psi_sum
        return psi

    def _build_info(
        self,
        *,
        contact_active: bool,
        contact_metrics,
        z_raw,
        z_normalized,
        psi,
        phi,
        theta_base_selected,
        delta_theta_raw,
        delta_theta,
        theta_selected,
        velocity_error_local,
        actual_twist_local,
        desired_twist_local,
        wrench_local,
        k_base,
        d_base,
        k_applied,
        d_applied,
        dxd_correction_local,
    ) -> dict:
        theta_selected = np.asarray(theta_selected, dtype=np.float64).reshape(-1)
        theta_base_selected = np.asarray(
            theta_base_selected,
            dtype=np.float64,
        ).reshape(-1)
        contact_metrics = (
            self._empty_contact_metrics()
            if contact_metrics is None
            else dict(contact_metrics)
        )
        return {
            "rbf_enabled": bool(self.enabled),
            "rbf_apply_to_control": bool(self.apply_to_control),
            "rbf_contact_active": bool(contact_active),
            "rbf_contact_state": bool(contact_metrics.get("state_active", contact_active)),
            "rbf_contact_enter_condition_met": bool(
                contact_metrics.get("enter_condition_met", False)
            ),
            "rbf_contact_exit_condition_met": bool(
                contact_metrics.get("exit_condition_met", False)
            ),
            "rbf_force_norm_local": float(contact_metrics.get("force_norm", 0.0)),
            "rbf_torque_norm_local": float(contact_metrics.get("torque_norm", 0.0)),
            "rbf_feature_norm": float(contact_metrics.get("feature_norm", 0.0)),
            "rbf_contact_enter_counter": int(contact_metrics.get("enter_counter", 0)),
            "rbf_contact_exit_counter": int(contact_metrics.get("exit_counter", 0)),
            "rbf_contact_hold_timer_sec": float(
                contact_metrics.get("hold_timer_sec", 0.0)
            ),
            "rbf_feature_mode": self.feature_mode,
            "rbf_feature_scales": self.feature_scales.copy(),
            "rbf_feature_window_size": int(self.feature_window_size),
            "rbf_feature_window_count": int(len(self.feature_window_frames)),
            "rbf_feature_window_ready": bool(self._window_feature_ready()),
            "rbf_contact_age_sec": float(self.contact_age_sec),
            "rbf_residual_update_period_sec": float(self.residual_update_period_sec),
            "rbf_feature_sample_period_sec": float(self.feature_sample_period_sec),
            "rbf_has_held_delta_theta": bool(self.has_held_delta_theta),
            "rbf_parameter_names": tuple(self.selected_parameter_names),
            "rbf_feature_z_raw": np.asarray(
                z_raw,
                dtype=np.float64,
            ).reshape(self.feature_dim),
            "rbf_feature_z": np.asarray(
                z_normalized,
                dtype=np.float64,
            ).reshape(self.feature_dim),
            "rbf_basis_activation": np.asarray(psi, dtype=np.float64).reshape(-1),
            "rbf_update_direction": np.asarray(phi, dtype=np.float64).reshape(-1),
            "rbf_theta_base_selected": theta_base_selected.copy(),
            "rbf_delta_theta_raw_selected": np.asarray(
                delta_theta_raw,
                dtype=np.float64,
            ).reshape(-1),
            "rbf_delta_theta_selected": np.asarray(
                delta_theta,
                dtype=np.float64,
            ).reshape(-1),
            "rbf_theta_selected": theta_selected.copy(),
            "rbf_theta_residual_selected": theta_selected - theta_base_selected,
            "rbf_velocity_error_local": np.asarray(
                velocity_error_local,
                dtype=np.float64,
            ).reshape(6),
            "rbf_actual_twist_local": np.asarray(
                actual_twist_local,
                dtype=np.float64,
            ).reshape(6),
            "rbf_desired_twist_local": np.asarray(
                desired_twist_local,
                dtype=np.float64,
            ).reshape(6),
            "rbf_wrench_local": np.asarray(wrench_local, dtype=np.float64).reshape(6),
            "rbf_k_base": np.asarray(k_base, dtype=np.float64).reshape(6),
            "rbf_d_base": np.asarray(d_base, dtype=np.float64).reshape(6),
            "rbf_k_applied": np.asarray(k_applied, dtype=np.float64).reshape(6),
            "rbf_d_applied": np.asarray(d_applied, dtype=np.float64).reshape(6),
            "rbf_dxd_correction_local": np.asarray(
                dxd_correction_local,
                dtype=np.float64,
            ).reshape(6),
        }

    def compute(
        self,
        *,
        nominal_k,
        nominal_d,
        desired_twist_local,
        actual_pose_w,
        actual_twist_w,
        wrench_world,
        control_dt: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        nominal_k = np.asarray(nominal_k, dtype=np.float64).reshape(6)
        nominal_d = np.asarray(nominal_d, dtype=np.float64).reshape(6)
        theta_base_full = self._compose_full_theta(
            nominal_k=nominal_k,
            nominal_d=nominal_d,
        )
        theta_base_selected = theta_base_full[self.parameter_indices]

        if self.parameter_dim == 0:
            self.last_info = self._build_info(
                contact_active=False,
                contact_metrics=self._empty_contact_metrics(),
                z_raw=np.zeros(self.feature_dim, dtype=np.float64),
                z_normalized=np.zeros(self.feature_dim, dtype=np.float64),
                psi=np.zeros(self.num_basis, dtype=np.float64),
                phi=np.zeros(0, dtype=np.float64),
                theta_base_selected=theta_base_selected,
                delta_theta_raw=np.zeros(0, dtype=np.float64),
                delta_theta=np.zeros(0, dtype=np.float64),
                theta_selected=theta_base_selected,
                velocity_error_local=np.zeros(6, dtype=np.float64),
                actual_twist_local=np.zeros(6, dtype=np.float64),
                desired_twist_local=np.asarray(
                    desired_twist_local,
                    dtype=np.float64,
                ).reshape(6),
                wrench_local=np.zeros(6, dtype=np.float64),
                k_base=nominal_k,
                d_base=nominal_d,
                k_applied=nominal_k,
                d_applied=nominal_d,
                dxd_correction_local=np.zeros(6, dtype=np.float64),
            )
            return (
                nominal_k.copy(),
                nominal_d.copy(),
                np.zeros(6, dtype=np.float64),
                self.last_info,
            )

        actual_pose_w = np.asarray(actual_pose_w, dtype=np.float64).reshape(7)
        actual_twist_w = np.asarray(actual_twist_w, dtype=np.float64).reshape(6)
        wrench_world = np.asarray(wrench_world, dtype=np.float64).reshape(6)
        rot_world_from_local = quat2mat_wxyz(actual_pose_w[3:])
        actual_twist_local = _rotate_spatial_to_local(rot_world_from_local, actual_twist_w)
        wrench_local = _rotate_spatial_to_local(rot_world_from_local, wrench_world)
        desired_twist_local = np.asarray(
            desired_twist_local,
            dtype=np.float64,
        ).reshape(6)
        velocity_error_local = desired_twist_local - actual_twist_local
        full_current_feature_frame_raw = self._compute_single_frame_feature_raw(
            wrench_local=wrench_local,
            velocity_error_local=velocity_error_local,
        )
        current_feature_frame_raw = (
            full_current_feature_frame_raw[:6].copy()
            if self.feature_mode == self.FEATURE_MODE_WINDOWED_FORCE_5X6D
            else full_current_feature_frame_raw
        )
        if self.feature_mode in {
            self.FEATURE_MODE_WINDOWED_5X12D,
            self.FEATURE_MODE_WINDOWED_FORCE_5X6D,
        }:
            z_raw_for_contact = current_feature_frame_raw
        else:
            z_raw_for_contact, _, _ = self._compute_features(
                desired_twist_local=desired_twist_local,
                actual_twist_local=actual_twist_local,
                wrench_local=wrench_local,
            )
        contact_active, contact_metrics = self._update_contact_state(
            wrench_local=wrench_local,
            z_raw=z_raw_for_contact,
            control_dt=control_dt,
        )
        if self.feature_mode in {
            self.FEATURE_MODE_WINDOWED_5X12D,
            self.FEATURE_MODE_WINDOWED_FORCE_5X6D,
        }:
            dt_sec = 0.0 if control_dt is None else max(float(control_dt), 0.0)
            if contact_active:
                self.contact_age_sec += dt_sec
                self.feature_sample_elapsed_sec += dt_sec
                should_sample = (
                    not self.feature_window_frames
                    or self.feature_sample_period_sec <= 0.0
                    or self.feature_sample_elapsed_sec
                    >= self.feature_sample_period_sec - 1e-12
                )
                if should_sample:
                    self._append_window_feature_frame(current_feature_frame_raw)
                    if self.feature_sample_period_sec > 0.0:
                        self.feature_sample_elapsed_sec = max(
                            0.0,
                            self.feature_sample_elapsed_sec - self.feature_sample_period_sec,
                        )
                z_raw = self._build_window_feature_raw(current_feature_frame_raw)
            else:
                self._clear_windowed_feature_state()
                z_raw = self._build_window_feature_raw(current_feature_frame_raw)
            z_normalized = z_raw / self.feature_scales
        else:
            z_raw, z_normalized, velocity_error_local = self._compute_features(
                desired_twist_local=desired_twist_local,
                actual_twist_local=actual_twist_local,
                wrench_local=wrench_local,
            )
        psi = self._compute_psi(z_normalized)
        phi = (
            self.weights.T @ psi
            if self.num_basis > 0 and self.parameter_dim > 0
            else np.zeros(self.parameter_dim, dtype=np.float64)
        )

        if self.feature_mode in {
            self.FEATURE_MODE_WINDOWED_5X12D,
            self.FEATURE_MODE_WINDOWED_FORCE_5X6D,
        }:
            if contact_active and self._window_feature_ready():
                self.residual_update_elapsed_sec += (
                    0.0 if control_dt is None else max(float(control_dt), 0.0)
                )
                should_refresh = (
                    not self.has_held_delta_theta
                    or self.residual_update_period_sec <= 0.0
                    or self.residual_update_elapsed_sec
                    >= self.residual_update_period_sec - 1e-12
                )
                if self.enabled and should_refresh:
                    self.held_delta_theta_raw = self.gamma * phi
                    self.has_held_delta_theta = True
                    if self.residual_update_period_sec > 0.0:
                        self.residual_update_elapsed_sec = max(
                            0.0,
                            self.residual_update_elapsed_sec - self.residual_update_period_sec,
                        )
                delta_theta_raw = (
                    self.held_delta_theta_raw.copy()
                    if self.enabled and self.has_held_delta_theta
                    else np.zeros(self.parameter_dim, dtype=np.float64)
                )
            else:
                self.held_delta_theta_raw = np.zeros(self.parameter_dim, dtype=np.float64)
                self.has_held_delta_theta = False
                self.residual_update_elapsed_sec = 0.0
                delta_theta_raw = np.zeros(self.parameter_dim, dtype=np.float64)
        elif self.enabled and contact_active:
            delta_theta_raw = self.gamma * phi
        else:
            delta_theta_raw = np.zeros(self.parameter_dim, dtype=np.float64)

        delta_theta = np.clip(delta_theta_raw, -self.delta_max, self.delta_max)
        theta_selected_next = np.clip(
            theta_base_selected + delta_theta,
            self.theta_min,
            self.theta_max,
        )
        self.theta_selected = theta_selected_next.copy()

        theta_full = theta_base_full.copy()
        theta_full[self.parameter_indices] = theta_selected_next
        k_applied = theta_full[:6].copy()
        d_applied = theta_full[6:12].copy()
        dxd_correction_local = theta_full[12:18].copy()
        self.last_info = self._build_info(
            contact_active=contact_active,
            contact_metrics=contact_metrics,
            z_raw=z_raw,
            z_normalized=z_normalized,
            psi=psi,
            phi=phi,
            theta_base_selected=theta_base_selected,
            delta_theta_raw=delta_theta_raw,
            delta_theta=delta_theta,
            theta_selected=theta_selected_next,
            velocity_error_local=velocity_error_local,
            actual_twist_local=actual_twist_local,
            desired_twist_local=desired_twist_local,
            wrench_local=wrench_local,
            k_base=nominal_k,
            d_base=nominal_d,
            k_applied=k_applied,
            d_applied=d_applied,
            dxd_correction_local=dxd_correction_local,
        )
        return k_applied, d_applied, dxd_correction_local, self.last_info


class Env(BaseEnv):
    """
    Minimal real-robot counterpart of the reference `env_fc_tcnhf1.py`.

    The reference project binds this env to a MuJoCo simulator and implements a
    full RL loop. Here we only build the initializer and shared state holders on
    top of `BaseEnv`, which is the real-robot communication entry point of this
    repository.
    """

    def __init__(
        self,
        get_data_path,
        config=None,
        base_pose=None,
        *,
        show_mode: str = "real",
        timestep_control: float = 0.01,
        step_max: int = 500,
        **kwargs,
    ) -> None:
        config = {} if config is None else dict(config)
        self.config = config
        self.show_mode = show_mode
        admittance_config = dict(config.get("admittance_controller", {}))

        self.admittance_dt = float(config.get("admittance_dt", timestep_control))
        self.rl_dt = float(config.get("rl_dt", self.admittance_dt))
        if self.admittance_dt <= 0.0:
            raise ValueError("`admittance_dt` must be positive.")
        if self.rl_dt <= 0.0:
            raise ValueError("`rl_dt` must be positive.")

        rl_micro_steps_float = self.rl_dt / self.admittance_dt
        self.rl_micro_steps = int(round(rl_micro_steps_float))
        if self.rl_micro_steps <= 0 or not np.isclose(
            rl_micro_steps_float,
            self.rl_micro_steps,
            atol=1e-9,
        ):
            raise ValueError(
                "`rl_dt / admittance_dt` must be a positive integer ratio for the "
                "real-robot env skeleton."
            )

        super().__init__(
            get_data_path=get_data_path,
            config=config,
            base_pose=base_pose,
            **kwargs,
        )

        self.history_len = int(config.get("history_len", 5))
        self.step_max = int(config.get("step_max", step_max))
        self.i_step = 0

        self.kin_obs_dim = int(config.get("kin_obs_dim", 12))
        self.force_obs_dim = int(config.get("force_obs_dim", 6))
        self.single_obs_dim = self.kin_obs_dim + self.force_obs_dim
        self.obs_dim = self.single_obs_dim * self.history_len
        self.action_dim = int(config.get("action_dim", 6))
        self.control_action_dim = 6
        if self.action_dim < self.control_action_dim:
            raise ValueError(
                "`action_dim` must be at least 6 so the env can decode 6D velocity commands."
            )
        self.k_action_dim = 6 if self.action_dim >= 12 else 0
        self.aux_action_dim = max(
            0,
            self.action_dim - self.control_action_dim - self.k_action_dim,
        )
        self.obs_history = deque(maxlen=self.history_len)

        self.xd = np.zeros(6, dtype=np.float64)
        self.dxd = np.zeros(6, dtype=np.float64)
        self.dxd_prev = np.zeros(6, dtype=np.float64)
        # Bias is defined in the TCP frame because the sensor is rigidly attached
        # to the tool. World/base outputs are produced by rotating this clean TCP
        # wrench into the requested frame on demand.
        self.wrench_bias_tcp = np.zeros(6, dtype=np.float64)
        # Backward-compatible alias. The stored values are now TCP-frame bias.
        self.wrench_bias = self.wrench_bias_tcp
        self.ctrl_f_ext_filtered = np.zeros(6, dtype=np.float64)

        self.default_kd = np.asarray(
            admittance_config.get(
                "kd",
                config.get(
                    "default_kd",
                    [200.0, 200.0, 200.0, 200.0, 200.0, 200.0],
                ),
            ),
            dtype=np.float64,
        ).reshape(6)
        self.default_dd = np.asarray(
            admittance_config.get(
                "dd",
                config.get(
                    "default_dd",
                    [300.0, 300.0, 300.0, 250.0, 250.0, 250.0],
                ),
            ),
            dtype=np.float64,
        ).reshape(6)
        self.default_md = np.asarray(
            admittance_config.get(
                "md",
                config.get("default_md", [3.0, 3.0, 3.0, 2.0, 2.0, 2.0]),
            ),
            dtype=np.float64,
        ).reshape(6)
        self.rbf_admittance_compensator = _RBFAdmittanceCompensator(
            config.get("rbf_admittance_compensation", {}),
            default_kd=self.default_kd,
            default_dd=self.default_dd,
        )
        self.admittance_compensation_mode = str(
            config.get("admittance_compensation_mode", "rbf")
        ).strip().lower()
        valid_compensation_modes = {"none", "rbf", "online_admittance_opt"}
        if self.admittance_compensation_mode not in valid_compensation_modes:
            raise ValueError(
                "`admittance_compensation_mode` must be one of "
                f"{sorted(valid_compensation_modes)}, got "
                f"{self.admittance_compensation_mode!r}."
            )
        online_opt_config = dict(config.get("online_admittance_optimization", {}))
        self.online_admittance_opt_enabled = bool(
            online_opt_config.pop(
                "enabled",
                self.admittance_compensation_mode == "online_admittance_opt",
            )
        )
        self.online_admittance_opt_apply_to_control = bool(
            online_opt_config.pop("apply_to_control", True)
        )
        online_opt_config.setdefault("dt", self.admittance_dt)
        self.online_admittance_optimizer = OnlineAdmittanceResidualOptimizer(
            online_opt_config
        )
        self.admittance_max_translational_error_m = float(
            admittance_config.get(
                "max_translational_error_m",
                config.get("max_translational_error_m", 0.015),
            )
        )
        self.admittance_max_rotational_error_rad = float(
            admittance_config.get(
                "max_rotational_error_rad",
                config.get("max_rotational_error_rad", 0.15),
            )
        )
        self.admittance_max_translational_speed_mps = float(
            admittance_config.get(
                "max_translational_speed_mps",
                config.get("max_translational_speed_mps", 0.05),
            )
        )
        self.admittance_max_rotational_speed_radps = float(
            admittance_config.get(
                "max_rotational_speed_radps",
                config.get("max_rotational_speed_radps", 0.2),
            )
        )
        self.last_action_dxd = np.zeros(6, dtype=np.float64)
        self.last_action_k = self.default_kd.copy()
        self.if_change_k_by_action = bool(config.get("if_change_k_by_action", True))
        self.admittance_action_damping_scale = float(
            config.get("admittance_action_damping_scale", 3.5)
        )
        compensation_gain_cfg = config.get(
            "execution_error_compensation_gain_xyz",
            config.get("execution_error_compensation_gain", 0.0),
        )
        self.execution_error_compensation_gain_xyz = (
            _parse_execution_error_compensation_vector(
                compensation_gain_cfg,
                "execution_error_compensation_gain_xyz",
            )
        )
        compensation_max_cfg = config.get(
            "execution_error_compensation_max_mps_xyz",
            config.get("execution_error_compensation_max_mps", 0.0),
        )
        self.execution_error_compensation_max_mps_xyz = (
            _parse_execution_error_compensation_vector(
                compensation_max_cfg,
                "execution_error_compensation_max_mps_xyz",
            )
        )
        self.execution_error_compensation_gain_6d = (
            self.execution_error_compensation_gain_xyz
        )
        self.execution_error_compensation_max_6d = (
            self.execution_error_compensation_max_mps_xyz
        )
        damping_gain_cfg = config.get(
            "execution_error_compensation_damping_gain_xyz",
            config.get("execution_error_compensation_damping_gain", 0.0),
        )
        self.execution_error_compensation_damping_gain_xyz = (
            _parse_execution_error_compensation_vector(
                damping_gain_cfg,
                "execution_error_compensation_damping_gain_xyz",
            )
        )
        integral_gain_cfg = config.get(
            "execution_error_compensation_integral_gain_xyz",
            config.get("execution_error_compensation_integral_gain", 0.0),
        )
        self.execution_error_compensation_integral_gain_xyz = (
            _parse_execution_error_compensation_vector(
                integral_gain_cfg,
                "execution_error_compensation_integral_gain_xyz",
            )
        )
        integral_limit_cfg = config.get(
            "execution_error_compensation_integral_limit_xyz",
            config.get("execution_error_compensation_integral_limit", 0.0),
        )
        self.execution_error_compensation_integral_limit_xyz = (
            _parse_execution_error_compensation_vector(
                integral_limit_cfg,
                "execution_error_compensation_integral_limit_xyz",
            )
        )
        self.execution_error_compensation_integral_leak = max(
            float(config.get("execution_error_compensation_integral_leak", 0.0)),
            0.0,
        )
        self.execution_error_compensation_reset_integral_during_contact = bool(
            config.get("execution_error_compensation_reset_integral_during_contact", True)
        )
        self.execution_error_compensation_integral = np.zeros(6, dtype=np.float64)
        self.execution_error_compensation_mode = str(
            config.get("execution_error_compensation_mode", "input_velocity")
        ).strip().lower()
        valid_execution_compensation_modes = {"input_velocity", "controller_output"}
        if self.execution_error_compensation_mode not in valid_execution_compensation_modes:
            raise ValueError(
                "`execution_error_compensation_mode` must be one of "
                f"{sorted(valid_execution_compensation_modes)}, got "
                f"{self.execution_error_compensation_mode!r}."
            )
        self.execution_error_compensation_clip_to_action_range = bool(
            config.get("execution_error_compensation_clip_to_action_range", True)
        )
        self.execution_error_compensation_disable_during_contact = bool(
            config.get(
                "execution_error_compensation_disable_during_contact",
                True,
            )
        )
        self.step_dry_run_no_servo = bool(
            config.get("step_dry_run_no_servo", False)
        )
        self.step_dry_run_print_action = bool(
            config.get(
                "step_dry_run_print_action",
                self.step_dry_run_no_servo,
            )
        )
        self.step_wait_mode = str(
            config.get("step_wait_mode", "")
        ).strip().lower()
        if not self.step_wait_mode:
            legacy_wait_for_rl_window = bool(
                config.get("step_wait_for_rl_window", True)
            )
            self.step_wait_mode = (
                "full_window" if legacy_wait_for_rl_window else "none"
            )
        valid_wait_modes = {"none", "applied_once", "full_window"}
        if self.step_wait_mode not in valid_wait_modes:
            raise ValueError(
                "`step_wait_mode` must be one of "
                f"{sorted(valid_wait_modes)}, got {self.step_wait_mode!r}."
            )
        self.step_wait_for_rl_window = self.step_wait_mode == "full_window"

        self.scale_pos = float(config.get("scale_pos", 10.0))
        self.scale_ori = float(config.get("scale_ori", 10.0))
        self.scale_vel = np.asarray(
            config.get("scale_vel", [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]),
            dtype=np.float64,
        ).reshape(6)
        self.scale_wrench = np.asarray(
            config.get(
                "scale_wrench",
                [1 / 30.0, 1 / 30.0, 1 / 30.0, 1 / 10.0, 1 / 10.0, 1 / 10.0],
            ),
            dtype=np.float64,
        ).reshape(6)
        self.vise_pose_w = np.asarray(
            config.get("vise_pose_w", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            dtype=np.float64,
        ).reshape(7)
        self.vise_pose_w[3:] = _normalize_quat_wxyz(self.vise_pose_w[3:])
        self.nominal_vise_pose_w = np.asarray(
            config.get("nominal_vise_pose_w", self.vise_pose_w),
            dtype=np.float64,
        ).reshape(7)
        self.nominal_vise_pose_w[3:] = _normalize_quat_wxyz(
            self.nominal_vise_pose_w[3:]
        )

        default_action_min = np.full(self.action_dim, -0.05, dtype=np.float64)
        default_action_max = np.full(self.action_dim, 0.05, dtype=np.float64)
        if self.k_action_dim == 6:
            default_action_min[6:12] = 100.0
            default_action_max[6:12] = 300.0
        self.action_min = np.asarray(
            config.get("action_min", default_action_min),
            dtype=np.float64,
        ).reshape(self.action_dim)
        self.action_max = np.asarray(
            config.get("action_max", default_action_max),
            dtype=np.float64,
        ).reshape(self.action_dim)
        self.action_range = (self.action_min, self.action_max)

        self.eef_dn_controller = CartesianAdmittanceController(
            md=np.diag(self.default_md),
            dd=np.diag(self.default_dd),
            kd=np.diag(self.default_kd),
            dt=self.admittance_dt,
            max_translational_error_m=self.admittance_max_translational_error_m,
            max_rotational_error_rad=self.admittance_max_rotational_error_rad,
            max_translational_speed_mps=self.admittance_max_translational_speed_mps,
            max_rotational_speed_radps=self.admittance_max_rotational_speed_radps,
        )

        self.ctrl_alpha = float(config.get("ctrl_alpha", 1.0))
        self.stop_wrench_norm_threshold = _parse_optional_positive_float(
            config.get("stop_wrench_norm_threshold", None),
            "stop_wrench_norm_threshold",
        )
        self.stop_vise_eef_world_z_diff_threshold = _parse_optional_positive_float(
            config.get("stop_vise_eef_world_z_diff_threshold", None),
            "stop_vise_eef_world_z_diff_threshold",
        )
        self.stop_vise_eef_world_x_diff_threshold = _parse_optional_positive_float(
            config.get("stop_vise_eef_world_x_diff_threshold", None),
            "stop_vise_eef_world_x_diff_threshold",
        )
        self.stop_vise_eef_world_y_diff_threshold = _parse_optional_positive_float(
            config.get("stop_vise_eef_world_y_diff_threshold", None),
            "stop_vise_eef_world_y_diff_threshold",
        )
        self.command_speed = int(config.get("command_speed", 20))
        self.command_block = bool(config.get("command_block", True))
        self.command_prune_by_limits = bool(config.get("command_prune_by_limits", True))
        self.command_trajectory_connect = int(config.get("command_trajectory_connect", 0))
        self.command_follow = bool(config.get("command_follow", True))
        self.command_expand = float(config.get("command_expand", 0.0))
        self.command_timeout_sec = float(config.get("command_timeout_sec", 10.0))
        self.command_interval_sec = float(config.get("command_interval_sec", 0.01))
        self.command_position_tolerance = float(
            config.get("command_position_tolerance", 0.05)
        )
        self.command_stable_reads = int(config.get("command_stable_reads", 2))
        self.command_fk_validation_position_tolerance = float(
            config.get("command_fk_validation_position_tolerance", 1e-6)
        )
        self.command_fk_validation_rotation_tolerance = float(
            config.get("command_fk_validation_rotation_tolerance", 1e-6)
        )
        self.command_transport = str(config.get("command_transport", "canfd")).lower()
        if self.command_transport != "canfd":
            raise ValueError(
                "Only `command_transport='canfd'` is supported in the real-robot RL env."
            )
        self.bias_estimation_duration_sec = float(
            config.get("bias_estimation_duration_sec", 1.0)
        )
        self.bias_estimation_interval_sec = float(
            config.get("bias_estimation_interval_sec", 0.01)
        )
        self.servo_dt_clip_sec = float(
            config.get("servo_dt_clip_sec", max(self.admittance_dt * 1.5, 0.015))
        )
        if self.servo_dt_clip_sec <= 0.0:
            raise ValueError("`servo_dt_clip_sec` must be positive.")
        self.servo_wait_timeout_sec = float(
            config.get("servo_wait_timeout_sec", max(1.0, self.rl_dt * 5.0))
        )
        if self.servo_wait_timeout_sec <= 0.0:
            raise ValueError("`servo_wait_timeout_sec` must be positive.")
        self._controller_initialized = False
        self._last_control_tick = None
        self._next_control_tick = None
        self._servo_lock = threading.Lock()
        self._servo_condition = threading.Condition(self._servo_lock)
        self._servo_stop_event = threading.Event()
        self._servo_thread = None
        self._servo_running = False
        self._target_velocity_cmd = np.zeros(6, dtype=np.float64)
        self._target_kd = self.default_kd.copy()
        self._target_dd = self.default_dd.copy()
        self._if_change_k_active = bool(self.if_change_k_by_action)
        self._target_velocity_seq = 0
        self._latest_applied_target_seq = 0
        self._latest_applied_target_iteration = 0
        self._servo_iteration = 0
        self._servo_trace_session_index = 0
        self.servo_loop_trace_enabled = bool(
            config.get("servo_loop_trace_enabled", False)
        )
        self.servo_loop_trace_path = config.get("servo_loop_trace_path", None)
        self.servo_loop_trace_decimation = max(
            1,
            int(config.get("servo_loop_trace_decimation", 1)),
        )
        self.servo_loop_trace_label = str(
            config.get("servo_loop_trace_label", "")
        )
        self._servo_trace_file = None
        self._servo_trace_writer = None
        self._servo_trace_lock = threading.Lock()
        self._servo_dt_records = deque(
            maxlen=max(1000, self.rl_micro_steps * max(self.step_max, 100))
        )
        self._latest_servo_info = self._build_servo_info(
            servo_iteration=0,
            applied_target_seq=0,
            applied_target_iteration=0,
            target_velocity_cmd=np.zeros(6, dtype=np.float64),
            raw_target_velocity_cmd=np.zeros(6, dtype=np.float64),
            execution_velocity_compensation=np.zeros(6, dtype=np.float64),
            execution_error_compensation_integral=np.zeros(6, dtype=np.float64),
            command_pose_w=None,
            actual_pose_w=None,
            actual_twist_w=None,
            actual_qpos_6d=np.zeros(6, dtype=np.float64),
            target_joint_6d=np.zeros(6, dtype=np.float64),
            actual_qvel_6d=np.zeros(6, dtype=np.float64),
            actual_qvel_time_sec=0.0,
            actual_pose_time_sec=0.0,
            actual_pose_fd_linear_w=np.zeros(3, dtype=np.float64),
            actual_pose_fd_dt_sec=0.0,
            pose_minus_qvel_time_sec=np.nan,
            wrench_world=np.zeros(6, dtype=np.float64),
            ik_fail=False,
            raw_dt=0.0,
            control_dt=0.0,
            error=None,
            desired_state_raw=np.zeros(6, dtype=np.float64),
            desired_state_limited=np.zeros(6, dtype=np.float64),
            controller_state=np.zeros(6, dtype=np.float64),
            controller_twist=np.zeros(6, dtype=np.float64),
            k_target=self.default_kd.copy(),
            k_applied=self.default_kd.copy(),
            if_change_k=self._if_change_k_active,
            target_translation_clip_m=0.0,
            target_rotation_clip_rad=0.0,
            translational_speed_clip_active=False,
            rotational_speed_clip_active=False,
            rbf_debug=self.rbf_admittance_compensator.last_info,
        )
        self._init_servo_loop_trace()
        self._last_actual_pose_w = None
        self._last_actual_pose_time_sec = None
        self._warned_missing_qvel_feedback = False
        self._latest_feedback_state_for_compensation = None

        self.real_robot_mode = True
        self.reference_backend = "mujoco"
        self.runtime_backend = "ros_real_robot"

    def reset(
        self,
        target_joint_6d=None,
        target_pose_b=None,
        *,
        reset_joint_pose=True,
        reset_gripper=True,
        joint_distance_threshold=1,
        d6_tcp_m=0.1612,
        prune_by_limits=True,
        speed=20,
        block=True,
        trajectory_connect=0,
        dof=None,
        fk_validation_position_tolerance=1e-6,
        fk_validation_rotation_tolerance=1e-6,
        timeout_sec=10.0,
        interval_sec=0.05,
        position_tolerance=0.01,
        stable_reads=2,
        capture_wrench_bias: bool = False,
        return_observation: bool = True,
    ):
        self.stop_servo()
        reset_result = super().reset(
            target_joint_6d=target_joint_6d,
            target_pose_b=target_pose_b,
            reset_joint_pose=reset_joint_pose,
            reset_gripper=reset_gripper,
            joint_distance_threshold=joint_distance_threshold,
            d6_tcp_m=d6_tcp_m,
            prune_by_limits=prune_by_limits,
            speed=speed,
            block=block,
            trajectory_connect=trajectory_connect,
            dof=dof,
            fk_validation_position_tolerance=fk_validation_position_tolerance,
            fk_validation_rotation_tolerance=fk_validation_rotation_tolerance,
            timeout_sec=timeout_sec,
            interval_sec=interval_sec,
            position_tolerance=position_tolerance,
            stable_reads=stable_reads,
        )

        self._sync_controller_state_from_robot(reset_timing=True)
        self.last_action_dxd.fill(0.0)
        self.last_action_k = self.default_kd.copy()
        self.execution_error_compensation_integral.fill(0.0)
        self.eef_dn_controller.set_gains(dd=self.default_dd, kd=self.default_kd)
        self.rbf_admittance_compensator.reset(
            nominal_k=self.default_kd,
            nominal_d=self.default_dd,
        )
        self.online_admittance_optimizer.reset()
        with self._servo_condition:
            self._target_kd = self.default_kd.copy()
            self._target_dd = self.default_dd.copy()
            self._if_change_k_active = bool(self.if_change_k_by_action)
        self.i_step = 0

        if capture_wrench_bias:
            self.measure_wrench_tcp_bias()
        else:
            self.wrench_bias_tcp.fill(0.0)

        initial_frame = self._get_single_frame()
        self.obs_history.clear()
        for _ in range(self.history_len):
            self.obs_history.append(initial_frame.copy())

        if return_observation:
            return self.get_observation()
        return reset_result

    def _clip_velocity_action(self, velocity_cmd: np.ndarray) -> np.ndarray:
        """将 6 维速度动作裁剪到环境允许的控制范围。"""
        velocity_cmd = np.asarray(velocity_cmd, dtype=np.float64).reshape(
            self.control_action_dim
        )
        action_lower = (
            self.action_min[: self.control_action_dim]
            if self.action_min.size >= self.control_action_dim
            else -np.inf
        )
        action_upper = (
            self.action_max[: self.control_action_dim]
            if self.action_max.size >= self.control_action_dim
            else np.inf
        )
        return np.clip(velocity_cmd, action_lower, action_upper)

    def _clip_k_action(self, k_target: np.ndarray) -> np.ndarray:
        """将动作中的 6 维刚度目标裁剪到环境允许范围。"""
        k_target = np.asarray(k_target, dtype=np.float64).reshape(6)
        if self.k_action_dim != 6:
            return self.default_kd.copy()

        k_lower = self.action_min[6:12]
        k_upper = self.action_max[6:12]
        return np.clip(k_target, k_lower, k_upper)

    def _compute_dd_from_k(self, k_target: np.ndarray) -> np.ndarray:
        """根据刚度目标构造与参考环境一致风格的阻尼参数。"""
        k_safe = np.maximum(np.asarray(k_target, dtype=np.float64).reshape(6), 1e-3)
        md_diag = np.diag(self.eef_dn_controller.Md).astype(np.float64, copy=False)
        return self.admittance_action_damping_scale * np.sqrt(md_diag * k_safe)

    def _resolve_nominal_admittance(
        self,
        *,
        k_target: np.ndarray,
        if_change_k: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        if bool(if_change_k):
            nominal_k = np.maximum(np.asarray(k_target, dtype=np.float64).reshape(6), 1e-3)
            nominal_d = self._compute_dd_from_k(nominal_k)
        else:
            nominal_k = self.default_kd.copy()
            nominal_d = self.default_dd.copy()
        return nominal_k, nominal_d

    def _set_target_admittance(self, k_target: np.ndarray, *, if_change_k: bool) -> np.ndarray:
        """
        更新后台导纳控制线程将要使用的目标增益。

        返回值是实际要应用到控制器的刚度向量：
        - 若 `if_change_k=True`，返回动作提供的 `k_target`
        - 若 `if_change_k=False`，返回默认刚度 `default_kd`
        """
        applied_k, applied_dd = self._resolve_nominal_admittance(
            k_target=k_target,
            if_change_k=if_change_k,
        )

        with self._servo_condition:
            self._target_kd = applied_k.copy()
            self._target_dd = applied_dd.copy()
            self._if_change_k_active = bool(if_change_k)
            self._servo_condition.notify_all()

        return applied_k

    def _set_target_control_action(
        self,
        velocity_cmd: np.ndarray,
        *,
        k_target: np.ndarray,
        if_change_k: bool,
    ) -> tuple[int, np.ndarray]:
        """
        原子更新一步控制所需的速度目标和导纳目标。

        这样可以保证后台 servo 线程在同一个目标序号下读取到一致的
        `velocity_cmd` 与 `Kd/Dd` 配置，避免它们跨周期错位。
        """
        velocity_cmd = self._clip_velocity_action(velocity_cmd)

        applied_k, applied_dd = self._resolve_nominal_admittance(
            k_target=k_target,
            if_change_k=if_change_k,
        )

        with self._servo_condition:
            self._target_velocity_cmd = velocity_cmd.copy()
            self._target_kd = applied_k.copy()
            self._target_dd = applied_dd.copy()
            self._if_change_k_active = bool(if_change_k)
            self._target_velocity_seq += 1
            target_seq = int(self._target_velocity_seq)
            self._servo_condition.notify_all()

        return target_seq, applied_k

    def _compute_online_admittance_optimized_gains(
        self,
        *,
        target_kd,
        target_dd,
        compensated_target_velocity_cmd,
        wrench_world,
        tick: float,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        optimizer = self.online_admittance_optimizer
        optimizer.add_force_sample(wrench_world, timestamp=tick)

        last_result = optimizer.last_result
        opt_debug = {
            "online_adm_opt_enabled": bool(self.online_admittance_opt_enabled),
            "online_adm_opt_apply_to_control": bool(
                self.online_admittance_opt_apply_to_control
            ),
            "online_adm_opt_mode_active": bool(
                self.admittance_compensation_mode == "online_admittance_opt"
            ),
            "online_adm_opt_force_buffer_samples": int(len(optimizer.force_buffer)),
        }
        if (
            self.online_admittance_opt_enabled
            and optimizer.should_optimize(now=tick)
        ):
            error = self.eef_dn_controller.x_c - self.xd
            velocity_error = (
                self.eef_dn_controller.x_c_dot
                - np.asarray(compensated_target_velocity_cmd, dtype=np.float64).reshape(6)
            )
            last_result = optimizer.solve(
                nominal_k=target_kd,
                nominal_d=target_dd,
                md=np.diag(self.eef_dn_controller.Md).copy(),
                error=error,
                velocity_error=velocity_error,
                dt=self.eef_dn_controller.dt,
                now=tick,
            )

        if last_result is not None:
            opt_debug.update(last_result.as_debug_dict())
            return (
                last_result.applied_k.copy(),
                last_result.applied_d.copy(),
                opt_debug,
            )

        opt_debug.update(
            {
                "online_adm_opt_success": False,
                "online_adm_opt_status": "waiting_for_first_optimization",
                "online_adm_opt_delta_k": np.zeros(6, dtype=np.float64),
                "online_adm_opt_delta_d": np.zeros(6, dtype=np.float64),
                "online_adm_opt_k_applied": np.asarray(
                    target_kd,
                    dtype=np.float64,
                ).reshape(6),
                "online_adm_opt_d_applied": np.asarray(
                    target_dd,
                    dtype=np.float64,
                ).reshape(6),
            }
        )
        return target_kd.copy(), target_dd.copy(), opt_debug

    def parse_action(self, action) -> dict:
        """
        解析策略输出的动作向量。

        约定如下：
        - 前 6 维：机械臂末端 6 维速度指令
        - 第 7~12 维：导纳刚度 `Kd` 的目标值
        - 剩余维度：保留附加动作，本环境当前不直接使用，但会原样保留在 info 中
        """
        action_array = np.asarray(action, dtype=np.float64).reshape(-1)
        if action_array.size < self.control_action_dim:
            raise ValueError("`action` must contain at least 6 velocity elements.")
        if np.any(~np.isfinite(action_array)):
            raise ValueError("`action` contains NaN or Inf values.")

        raw_velocity_cmd = action_array[: self.control_action_dim].copy()
        velocity_cmd = self._clip_velocity_action(raw_velocity_cmd)

        if self.k_action_dim == 6 and action_array.size >= 12:
            raw_k_target = action_array[6:12].copy()
            k_target = self._clip_k_action(raw_k_target)
            aux_action = action_array[12:].copy()
        else:
            raw_k_target = self.default_kd.copy()
            k_target = self.default_kd.copy()
            aux_action = action_array[self.control_action_dim :].copy()

        return {
            "raw_action": action_array.copy(),
            "raw_velocity_cmd": raw_velocity_cmd,
            "velocity_cmd": velocity_cmd,
            "raw_k_target": raw_k_target,
            "k_target": k_target,
            "aux_action": aux_action,
        }

    def step(self, action, if_change_k: bool | None = None):
        if not self._controller_initialized:
            self.reset(capture_wrench_bias=False)

        parsed_action = self.parse_action(action)
        velocity_cmd = parsed_action["velocity_cmd"]
        use_action_k = (
            self.if_change_k_by_action if if_change_k is None else bool(if_change_k)
        )
        loop_start_tick = time.perf_counter()

        if self.step_dry_run_no_servo:
            target_seq, applied_k = self._set_target_control_action(
                velocity_cmd,
                k_target=parsed_action["k_target"],
                if_change_k=use_action_k,
            )
            applied_iteration = 0
            target_iteration = 0
            servo_info = self.get_latest_servo_info()

            if self.step_dry_run_print_action:
                print(
                    "[RLEnv.step][dry_run] "
                    f"raw_action={np.array2string(parsed_action['raw_action'], precision=4)} "
                    f"velocity_cmd={np.array2string(parsed_action['velocity_cmd'], precision=4)} "
                    f"k_target={np.array2string(parsed_action['k_target'], precision=4)} "
                    f"k_applied={np.array2string(applied_k, precision=4)} "
                    f"if_change_k={use_action_k}"
                )
        else:
            self.start_servo(sync_from_robot=False)
            target_seq, applied_k = self._set_target_control_action(
                velocity_cmd,
                k_target=parsed_action["k_target"],
                if_change_k=use_action_k,
            )
            if self.step_wait_mode == "full_window":
                applied_iteration = self._wait_for_target_velocity_applied(
                    target_seq,
                    timeout_sec=self.servo_wait_timeout_sec,
                )
                target_iteration = applied_iteration + self.rl_micro_steps - 1
                self._wait_for_servo_iteration(
                    target_iteration,
                    timeout_sec=self.servo_wait_timeout_sec,
                )
            elif self.step_wait_mode == "applied_once":
                applied_iteration = self._wait_for_target_velocity_applied(
                    target_seq,
                    timeout_sec=self.servo_wait_timeout_sec,
                )
                target_iteration = applied_iteration
            else:
                latest_servo_info = self.get_latest_servo_info()
                applied_iteration = int(
                    latest_servo_info.get("applied_target_iteration", 0)
                )
                target_iteration = int(
                    latest_servo_info.get("servo_iteration", applied_iteration)
                )
            servo_info = self.get_latest_servo_info()

        self.last_action_dxd = velocity_cmd.copy()
        self.last_action_k = parsed_action["k_target"].copy()
        self.i_step += 1

        current_frame = self._get_single_frame()
        self.obs_history.append(current_frame.copy())
        next_obs = self.get_observation()

        if self.step_dry_run_no_servo or self.step_wait_mode != "full_window":
            microstep_dt = np.asarray([], dtype=np.float64)
            microstep_dt_raw = np.asarray([], dtype=np.float64)
        else:
            microstep_dt, microstep_dt_raw = self._collect_servo_dt_samples(
                start_iteration=applied_iteration,
                end_iteration=target_iteration,
            )

        reward = 0.0
        time_limit = self.i_step >= self.step_max
        actual_pose_w = np.asarray(
            servo_info["actual_pose_w"],
            dtype=np.float64,
        ).reshape(7)
        actual_twist_w = np.asarray(
            servo_info["actual_twist_w"],
            dtype=np.float64,
        ).reshape(6)
        wrench_world = np.asarray(
            servo_info["wrench_world"],
            dtype=np.float64,
        ).reshape(6)
        wrench_world_norm = float(np.linalg.norm(wrench_world))
        vise_eef_world_x_diff = float(
            np.abs(float(self.vise_pose_w[0]) - float(actual_pose_w[0]))
        )
        vise_eef_world_y_diff = float(
            np.abs(float(self.vise_pose_w[1]) - float(actual_pose_w[1]))
        )
        vise_eef_world_z_diff = float(
            np.abs(float(self.vise_pose_w[2]) - float(actual_pose_w[2]))
        )
        wrench_limit_stop = bool(
            self.stop_wrench_norm_threshold is not None
            and wrench_world_norm > self.stop_wrench_norm_threshold
        )
        vise_eef_world_x_diff_stop = bool(
            self.stop_vise_eef_world_x_diff_threshold is not None
            and vise_eef_world_x_diff < self.stop_vise_eef_world_x_diff_threshold
        )
        vise_eef_world_y_diff_stop = bool(
            self.stop_vise_eef_world_y_diff_threshold is not None
            and vise_eef_world_y_diff < self.stop_vise_eef_world_y_diff_threshold
        )
        vise_eef_world_z_diff_stop = bool(
            self.stop_vise_eef_world_z_diff_threshold is not None
            and vise_eef_world_z_diff < self.stop_vise_eef_world_z_diff_threshold
        )
        vise_eef_world_pos_thresholds_enabled = [
            self.stop_vise_eef_world_x_diff_threshold is not None,
            self.stop_vise_eef_world_y_diff_threshold is not None,
            self.stop_vise_eef_world_z_diff_threshold is not None,
        ]
        vise_eef_world_pos_stop = bool(
            any(vise_eef_world_pos_thresholds_enabled)
            and (not vise_eef_world_pos_thresholds_enabled[0] or vise_eef_world_x_diff_stop)
            and (not vise_eef_world_pos_thresholds_enabled[1] or vise_eef_world_y_diff_stop)
            and (not vise_eef_world_pos_thresholds_enabled[2] or vise_eef_world_z_diff_stop)
        )
        done = bool(
            servo_info["ik_fail"]
            or servo_info["servo_error"] is not None
            or wrench_limit_stop
            or vise_eef_world_pos_stop
            or time_limit
        )
        applied_k_info = np.asarray(
            servo_info.get("k_applied", applied_k),
            dtype=np.float64,
        ).reshape(6)
        info = {
            "raw_action": parsed_action["raw_action"],
            "raw_velocity_cmd": parsed_action["raw_velocity_cmd"],
            "raw_k_target": parsed_action["raw_k_target"],
            "ik_fail": bool(servo_info["ik_fail"]),
            "servo_error": servo_info["servo_error"],
            "time_limit": time_limit,
            "wrench_limit_stop": wrench_limit_stop,
            "vise_eef_world_pos_stop": vise_eef_world_pos_stop,
            "vise_eef_world_x_diff_stop": vise_eef_world_x_diff_stop,
            "vise_eef_world_y_diff_stop": vise_eef_world_y_diff_stop,
            "vise_eef_world_z_diff_stop": vise_eef_world_z_diff_stop,
            "wrench_world_norm": wrench_world_norm,
            "vise_eef_world_x_diff": vise_eef_world_x_diff,
            "vise_eef_world_y_diff": vise_eef_world_y_diff,
            "vise_eef_world_z_diff": vise_eef_world_z_diff,
            "stop_wrench_norm_threshold": self.stop_wrench_norm_threshold,
            "stop_vise_eef_world_x_diff_threshold": self.stop_vise_eef_world_x_diff_threshold,
            "stop_vise_eef_world_y_diff_threshold": self.stop_vise_eef_world_y_diff_threshold,
            "stop_vise_eef_world_z_diff_threshold": self.stop_vise_eef_world_z_diff_threshold,
            "velocity_cmd": velocity_cmd.copy(),
            "applied_velocity_cmd": np.asarray(
                servo_info.get("target_velocity_cmd", velocity_cmd),
                dtype=np.float64,
            ).reshape(6),
            "raw_target_velocity_cmd": np.asarray(
                servo_info.get("raw_target_velocity_cmd", velocity_cmd),
                dtype=np.float64,
            ).reshape(6),
            "execution_velocity_compensation": np.asarray(
                servo_info.get(
                    "execution_velocity_compensation",
                    np.zeros(6, dtype=np.float64),
                ),
                dtype=np.float64,
            ).reshape(6),
            "execution_error_compensation_integral": np.asarray(
                servo_info.get(
                    "execution_error_compensation_integral",
                    np.zeros(6, dtype=np.float64),
                ),
                dtype=np.float64,
            ).reshape(6),
            "dry_run_no_servo": bool(self.step_dry_run_no_servo),
            "step_wait_mode": self.step_wait_mode,
            "step_wait_for_rl_window": bool(self.step_wait_for_rl_window),
            "if_change_k": bool(use_action_k),
            "k": parsed_action["k_target"].copy(),
            "k_target": parsed_action["k_target"].copy(),
            "k_applied_final": applied_k_info.copy(),
            "k_applied_min": applied_k_info.copy(),
            "k_applied_max": applied_k_info.copy(),
            "desired_state_raw_w": np.asarray(
                servo_info.get("desired_state_raw_w", np.zeros(6, dtype=np.float64)),
                dtype=np.float64,
            ).reshape(6),
            "desired_state_limited_w": np.asarray(
                servo_info.get(
                    "desired_state_limited_w",
                    np.zeros(6, dtype=np.float64),
                ),
                dtype=np.float64,
            ).reshape(6),
            "controller_state_w": np.asarray(
                servo_info.get("controller_state_w", np.zeros(6, dtype=np.float64)),
                dtype=np.float64,
            ).reshape(6),
            "controller_twist_w": np.asarray(
                servo_info.get("controller_twist_w", np.zeros(6, dtype=np.float64)),
                dtype=np.float64,
            ).reshape(6),
            "target_translation_clip_m": float(
                servo_info.get("target_translation_clip_m", 0.0)
            ),
            "target_rotation_clip_rad": float(
                servo_info.get("target_rotation_clip_rad", 0.0)
            ),
            "translational_speed_clip_active": bool(
                servo_info.get("translational_speed_clip_active", False)
            ),
            "rotational_speed_clip_active": bool(
                servo_info.get("rotational_speed_clip_active", False)
            ),
            "aux_action": parsed_action["aux_action"],
            "target_velocity_seq": target_seq,
            "applied_target_iteration": int(applied_iteration),
            "servo_iteration": int(servo_info["servo_iteration"]),
            "command_pose_w": (
                None
                if servo_info["command_pose_w"] is None
                else np.asarray(servo_info["command_pose_w"], dtype=np.float64).copy()
            ),
            "actual_pose_w": np.asarray(
                actual_pose_w,
                dtype=np.float64,
            ).reshape(7),
            "actual_twist_w": np.asarray(
                actual_twist_w,
                dtype=np.float64,
            ).reshape(6),
            "actual_qpos_6d": np.asarray(
                servo_info.get("actual_qpos_6d", np.zeros(6, dtype=np.float64)),
                dtype=np.float64,
            ).reshape(6),
            "target_joint_6d": np.asarray(
                servo_info.get("target_joint_6d", np.zeros(6, dtype=np.float64)),
                dtype=np.float64,
            ).reshape(6),
            "actual_qvel_6d": np.asarray(
                servo_info["actual_qvel_6d"],
                dtype=np.float64,
            ).reshape(6),
            "actual_qvel_time_sec": float(
                servo_info.get("actual_qvel_time_sec", 0.0)
            ),
            "actual_pose_time_sec": float(
                servo_info.get("actual_pose_time_sec", 0.0)
            ),
            "actual_pose_fd_linear_w": np.asarray(
                servo_info.get(
                    "actual_pose_fd_linear_w",
                    np.zeros(3, dtype=np.float64),
                ),
                dtype=np.float64,
            ).reshape(3),
            "actual_pose_fd_dt_sec": float(
                servo_info.get("actual_pose_fd_dt_sec", 0.0)
            ),
            "pose_minus_qvel_time_sec": float(
                servo_info.get("pose_minus_qvel_time_sec", float("nan"))
            ),
            "wrench_world": np.asarray(
                wrench_world,
                dtype=np.float64,
            ).reshape(6),
            "command_transport": self.command_transport,
            "command_block": self.command_block,
            "command_follow": self.command_follow,
            "command_expand": self.command_expand,
            "command_trajectory_connect": self.command_trajectory_connect,
            "servo_running": self.servo_running,
            "microstep_dt": microstep_dt,
            "microstep_dt_raw": microstep_dt_raw,
            "servo_control_dt_sec": float(servo_info["control_dt_sec"]),
            "servo_raw_dt_sec": float(servo_info["raw_dt_sec"]),
            "step_wall_time_sec": float(time.perf_counter() - loop_start_tick),
        }
        for key, value in servo_info.items():
            if not (
                key.startswith("rbf_")
                or key.startswith("online_adm_opt")
                or key == "admittance_compensation_mode"
            ):
                continue
            if isinstance(value, np.ndarray):
                info[key] = value.copy()
            else:
                info[key] = value
        return next_obs, reward, done, info

    def run_async_policy_loop(
        self,
        *,
        policy,
        total_steps: int,
        result_queue,
        stop_event,
        if_change_k: bool | None = None,
        policy_period_sec: float | None = None,
    ) -> None:
        """
        以固定 `rl_dt` 节拍运行异步策略循环。

        这个循环只负责：
        - 按节拍读取观测
        - 调用 `policy.act(...)` 计算动作
        - 调用 `env.step(action)` 非阻塞地下发最新动作

        导纳 / servo 的细粒度积分仍由后台 servo 线程按 `admittance_dt`
        独立执行。调用方通过 `result_queue` 获取每步的原始执行结果。
        """
        total_steps = int(total_steps)
        if total_steps < 0:
            raise ValueError("`total_steps` must be non-negative.")

        if policy_period_sec is None:
            policy_period_sec = self.rl_dt
        else:
            policy_period_sec = float(policy_period_sec)

        if policy_period_sec <= 0.0:
            raise ValueError("`policy_period_sec` must be positive.")

        loop_start_tick = time.perf_counter()
        next_policy_tick = loop_start_tick

        try:
            for step_idx in range(total_steps):
                if stop_event.is_set():
                    result_queue.put(
                        {
                            "type": "stopped",
                            "step_idx": step_idx,
                        }
                    )
                    return

                sleep_sec = next_policy_tick - time.perf_counter()
                if sleep_sec > 0.0:
                    stop_event.wait(timeout=sleep_sec)
                    if stop_event.is_set():
                        result_queue.put(
                            {
                                "type": "stopped",
                                "step_idx": step_idx,
                            }
                        )
                        return

                tick_start = time.perf_counter()
                schedule_lag_sec = max(0.0, tick_start - next_policy_tick)

                obs = self.get_observation(flatten=True)
                infer_start = time.perf_counter()
                action_info = policy.act(obs, return_info=True)
                infer_time_sec = time.perf_counter() - infer_start

                step_start = time.perf_counter()
                next_obs, reward, done, info = self.step(
                    action_info["raw_action"],
                    if_change_k=if_change_k,
                )
                step_wall_time_sec = time.perf_counter() - step_start

                result_queue.put(
                    {
                        "type": "step",
                        "step_idx": step_idx + 1,
                        "obs": obs,
                        "action_info": action_info,
                        "policy_timing": dict(action_info.get("timing", {})),
                        "next_obs": next_obs,
                        "reward": reward,
                        "done": done,
                        "info": info,
                        "loop_elapsed_sec": float(step_start - loop_start_tick),
                        "schedule_lag_sec": schedule_lag_sec,
                        "infer_time_sec": infer_time_sec,
                        "step_wall_time_sec": step_wall_time_sec,
                    }
                )

                next_policy_tick += policy_period_sec
                now_after_step = time.perf_counter()
                if next_policy_tick <= now_after_step:
                    missed_ticks = (
                        int((now_after_step - next_policy_tick) // policy_period_sec) + 1
                    )
                    next_policy_tick += missed_ticks * policy_period_sec

                if done:
                    result_queue.put(
                        {
                            "type": "done",
                            "step_idx": step_idx + 1,
                            "info": info,
                            "loop_elapsed_sec": float(step_start - loop_start_tick),
                        }
                    )
                    return

            result_queue.put(
                {
                    "type": "finished",
                    "step_idx": total_steps,
                }
            )
        except Exception as exc:
            result_queue.put(
                {
                    "type": "error",
                    "error": exc,
                    "step_idx": None,
                }
            )

    def _wrench_tcp_to_world(self, wrench_tcp) -> np.ndarray:
        """Rotate a TCP-frame wrench into the world frame without point shift."""
        wrench_tcp = np.asarray(wrench_tcp, dtype=np.float64).reshape(6)
        tcp_pose_b, _ = self.get_tcp_pose_base_state()
        rot_base_from_tcp = quat2mat_wxyz(tcp_pose_b[3:])

        wrench_base = np.empty(6, dtype=np.float64)
        wrench_base[:3] = rot_base_from_tcp @ wrench_tcp[:3]
        wrench_base[3:] = rot_base_from_tcp @ wrench_tcp[3:]

        wrench_world = np.empty(6, dtype=np.float64)
        wrench_world[:3] = self.rot_world_from_base @ wrench_base[:3]
        wrench_world[3:] = self.rot_world_from_base @ wrench_base[3:]
        return wrench_world

    def _get_wrench_world_filtered_clean(self) -> np.ndarray:
        wrench_tcp, _ = self.get_wrench_tcp_filtered_state()
        wrench_tcp = np.asarray(wrench_tcp, dtype=np.float64).reshape(6)
        wrench_tcp_clean = wrench_tcp - self.wrench_bias_tcp
        return self._wrench_tcp_to_world(wrench_tcp_clean)

    def measure_wrench_tcp_bias(
        self,
        duration_sec: float | None = None,
        sample_interval_sec: float | None = None,
        *,
        reset_controller_timing: bool = True,
    ) -> dict:
        """
        让机械臂保持静止一段时间，估计 TCP 系滤波六维力偏置。

        该函数不会主动移动机械臂，只是在当前位置持续读取
        `get_wrench_tcp_filtered_state()`，并以时间平均值作为 `self.wrench_bias_tcp`。
        """
        was_servo_running = self.servo_running
        if was_servo_running:
            self.stop_servo()

        duration_sec = (
            self.bias_estimation_duration_sec
            if duration_sec is None
            else float(duration_sec)
        )
        sample_interval_sec = (
            self.bias_estimation_interval_sec
            if sample_interval_sec is None
            else float(sample_interval_sec)
        )

        if duration_sec <= 0.0:
            raise ValueError("`duration_sec` must be positive.")
        if sample_interval_sec <= 0.0:
            raise ValueError("`sample_interval_sec` must be positive.")

        self._sync_controller_state_from_robot(reset_timing=reset_controller_timing)
        self.last_action_dxd.fill(0.0)
        self.dxd.fill(0.0)
        self.dxd_prev.fill(0.0)

        samples = []
        timestamps = []
        start_time = time.perf_counter()
        next_sample_time = start_time

        while True:
            now = time.perf_counter()
            elapsed = now - start_time
            if elapsed >= duration_sec and samples:
                break

            wrench_tcp, wrench_time = self.get_wrench_tcp_filtered_state()
            samples.append(np.asarray(wrench_tcp, dtype=np.float64).reshape(6))
            timestamps.append(np.asarray(wrench_time, dtype=np.float64).copy())

            next_sample_time += sample_interval_sec
            sleep_sec = next_sample_time - time.perf_counter()
            if sleep_sec > 0.0:
                time.sleep(sleep_sec)
            else:
                next_sample_time = time.perf_counter()

        samples_array = np.asarray(samples, dtype=np.float64)
        bias_mean = np.mean(samples_array, axis=0)
        bias_std = np.std(samples_array, axis=0)
        self.wrench_bias_tcp[:] = bias_mean
        self.ctrl_f_ext_filtered = self.wrench_world_filtered_clean.copy()

        if was_servo_running:
            self.start_servo(sync_from_robot=True)

        bias_world_at_capture = self._wrench_tcp_to_world(bias_mean)

        return {
            "wrench_bias": bias_mean.copy(),
            "wrench_bias_std": bias_std.copy(),
            "wrench_bias_tcp": bias_mean.copy(),
            "wrench_bias_tcp_std": bias_std.copy(),
            "wrench_bias_world_at_capture": bias_world_at_capture.copy(),
            "num_samples": int(samples_array.shape[0]),
            "duration_sec": float(time.perf_counter() - start_time),
            "sample_interval_sec": sample_interval_sec,
            "timestamps": timestamps,
            "samples": samples_array,
        }

    def measure_wrench_world_bias(
        self,
        duration_sec: float | None = None,
        sample_interval_sec: float | None = None,
        *,
        reset_controller_timing: bool = True,
    ) -> dict:
        """
        Backward-compatible wrapper.

        The bias is now estimated and stored in the TCP frame, which matches the
        sensor mounting. Returned `wrench_bias` values are therefore TCP-frame
        bias; use `wrench_bias_world_at_capture` if you need the same bias
        expressed in the world frame at the capture pose.
        """
        return self.measure_wrench_tcp_bias(
            duration_sec=duration_sec,
            sample_interval_sec=sample_interval_sec,
            reset_controller_timing=reset_controller_timing,
        )

    def stop_and_hold(
        self,
        *,
        speed: int | None = None,
        timeout_sec: float = 3.0,
        interval_sec: float = 0.05,
        position_tolerance: float = 0.05,
        stable_reads: int = 2,
    ):
        """
        发送当前位置保持命令，尽量让机械臂在退出前稳定停住。

        这不是底层急停，只是读取当前关节反馈后，再用阻塞模式重发一次
        “保持当前位置”的关节命令。
        """
        self.stop_servo()

        if self.node is None or self._commander is None:
            return None

        current_qpos, _ = self.get_qpos_state()
        current_qpos = np.asarray(current_qpos, dtype=np.float64).reshape(self.arm_joint_num)

        self.last_action_dxd.fill(0.0)
        self.dxd.fill(0.0)
        self.dxd_prev.fill(0.0)
        self._sync_controller_state_from_robot(reset_timing=True)

        return self.move_arm_joints(
            target_joint=current_qpos,
            speed=self.command_speed if speed is None else int(speed),
            block=True,
            trajectory_connect=0,
            dof=self.arm_joint_num,
            timeout_sec=timeout_sec,
            interval_sec=interval_sec,
            position_tolerance=position_tolerance,
            stable_reads=stable_reads,
        )

    def _sync_controller_state_from_robot(self, *, reset_timing: bool) -> None:
        current_pose_w, _ = self.get_eef_pose_world_state()
        current_twist_w, _ = self.get_eef_vel_world()
        current_state = _pose_wxyz_to_state(current_pose_w)
        current_twist_w = np.asarray(current_twist_w, dtype=np.float64).reshape(6)

        self.xd = current_state.copy()
        self.dxd.fill(0.0)
        self.dxd_prev.fill(0.0)
        self.ctrl_f_ext_filtered.fill(0.0)
        self.eef_dn_controller.reset(x_c=current_state, x_c_dot=current_twist_w)
        self._controller_initialized = True

        if reset_timing:
            now = time.perf_counter()
            self._last_control_tick = now
            self._next_control_tick = now + self.admittance_dt

    def _copy_feedback_state(self, feedback_state: dict | None) -> dict | None:
        if feedback_state is None:
            return None
        copied = {}
        for key, value in feedback_state.items():
            if isinstance(value, np.ndarray):
                copied[key] = value.copy()
            else:
                copied[key] = value
        return copied

    def _compute_execution_velocity_compensation(
        self,
        *,
        feedback_state: dict | None,
        previous_command_pose_w=None,
        controller_state_w=None,
        controller_twist_w=None,
        dt: float | None = None,
    ) -> np.ndarray:
        compensation = np.zeros(6, dtype=np.float64)
        active_gain = (
            np.any(self.execution_error_compensation_gain_xyz > 0.0)
            or np.any(self.execution_error_compensation_damping_gain_xyz > 0.0)
            or np.any(self.execution_error_compensation_integral_gain_xyz > 0.0)
        )
        if (
            feedback_state is None
            or not active_gain
            or np.all(self.execution_error_compensation_max_mps_xyz <= 0.0)
        ):
            return compensation
        if (
            self.execution_error_compensation_disable_during_contact
            and self.rbf_admittance_compensator.contact_state_active
        ):
            if self.execution_error_compensation_reset_integral_during_contact:
                self.execution_error_compensation_integral.fill(0.0)
            return compensation

        actual_pose_w = np.asarray(
            feedback_state["actual_pose_w"],
            dtype=np.float64,
        ).reshape(7)
        actual_twist_w = np.asarray(
            feedback_state.get("actual_twist_w", np.zeros(6, dtype=np.float64)),
            dtype=np.float64,
        ).reshape(6)

        if self.execution_error_compensation_mode == "controller_output":
            if controller_state_w is None or controller_twist_w is None:
                return compensation
            controller_state_w = np.asarray(
                controller_state_w,
                dtype=np.float64,
            ).reshape(6)
            controller_twist_w = np.asarray(
                controller_twist_w,
                dtype=np.float64,
            ).reshape(6)
            target_pose_w = _state_to_pose_wxyz(controller_state_w)
            pose_pos_err_w = controller_state_w[:3] - actual_pose_w[:3]
            rot_target_world_from_local = quat2mat_wxyz(target_pose_w[3:])
            twist_err_w = controller_twist_w - actual_twist_w
        else:
            if previous_command_pose_w is None:
                return compensation
            target_pose_w = np.asarray(
                previous_command_pose_w,
                dtype=np.float64,
            ).reshape(7)
            pose_pos_err_w = target_pose_w[:3] - actual_pose_w[:3]
            rot_target_world_from_local = quat2mat_wxyz(target_pose_w[3:])
            twist_err_w = np.zeros(6, dtype=np.float64)

        rot_actual_world_from_local = quat2mat_wxyz(actual_pose_w[3:])
        rot_err_world = (
            rot_target_world_from_local @ rot_actual_world_from_local.T
        )
        pose_rot_err_w = _quat_wxyz_to_rotvec(mat2quat_wxyz(rot_err_world))
        pose_err_w = np.concatenate(
            [pose_pos_err_w, pose_rot_err_w],
            axis=0,
        )
        if (
            np.any(self.execution_error_compensation_integral_gain_xyz > 0.0)
            and np.any(self.execution_error_compensation_integral_limit_xyz > 0.0)
        ):
            dt_sec = 0.0 if dt is None else max(float(dt), 0.0)
            if dt_sec > 0.0:
                if self.execution_error_compensation_integral_leak > 0.0:
                    leak_scale = max(
                        0.0,
                        1.0 - self.execution_error_compensation_integral_leak * dt_sec,
                    )
                    self.execution_error_compensation_integral *= leak_scale
                self.execution_error_compensation_integral += pose_err_w * dt_sec
                self.execution_error_compensation_integral = np.clip(
                    self.execution_error_compensation_integral,
                    -self.execution_error_compensation_integral_limit_xyz,
                    self.execution_error_compensation_integral_limit_xyz,
                )
        compensation = (
            self.execution_error_compensation_gain_xyz * pose_err_w
            + self.execution_error_compensation_damping_gain_xyz * twist_err_w
            + self.execution_error_compensation_integral_gain_xyz
            * self.execution_error_compensation_integral
        )
        compensation = np.clip(
            compensation,
            -self.execution_error_compensation_max_mps_xyz,
            self.execution_error_compensation_max_mps_xyz,
        )
        return compensation

    def _policy_velocity_local_to_world(
        self,
        velocity_cmd_local,
        *,
        feedback_state: dict | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        velocity_cmd_local = np.asarray(
            velocity_cmd_local,
            dtype=np.float64,
        ).reshape(6)
        if feedback_state is None:
            return velocity_cmd_local.copy(), np.eye(3, dtype=np.float64)

        actual_pose_w = np.asarray(
            feedback_state["actual_pose_w"],
            dtype=np.float64,
        ).reshape(7)
        rot_world_from_local = quat2mat_wxyz(actual_pose_w[3:])
        velocity_cmd_world = _rotate_spatial_to_world(
            rot_world_from_local,
            velocity_cmd_local,
        )
        return velocity_cmd_world, rot_world_from_local

    def _sleep_until(self, deadline: float, *, stop_event=None) -> bool:
        while True:
            if stop_event is not None and stop_event.is_set():
                return False
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                return True
            if remaining > 0.002:
                wait_sec = remaining - 0.001
            else:
                wait_sec = min(remaining, 0.001)

            if stop_event is None:
                time.sleep(wait_sec)
            else:
                stop_event.wait(wait_sec)

    @staticmethod
    def _scalarize_time_value(time_value) -> float:
        time_array = np.atleast_1d(np.asarray(time_value, dtype=np.float64)).reshape(-1)
        if time_array.size == 0:
            return 0.0
        return float(time_array[0])

    def _compute_pose_fd_linear_velocity(
        self,
        pose_w,
        pose_time_sec: float,
    ) -> tuple[np.ndarray, float]:
        pose_w = np.asarray(pose_w, dtype=np.float64).reshape(7)
        pose_time_sec = float(pose_time_sec)
        fd_linear_w = np.zeros(3, dtype=np.float64)
        fd_dt_sec = 0.0

        last_pose_w = self._last_actual_pose_w
        last_pose_time_sec = self._last_actual_pose_time_sec
        if (
            last_pose_w is not None
            and last_pose_time_sec is not None
            and pose_time_sec > last_pose_time_sec + 1e-9
        ):
            fd_dt_sec = pose_time_sec - last_pose_time_sec
            fd_linear_w = (pose_w[:3] - last_pose_w[:3]) / fd_dt_sec

        if pose_time_sec > 0.0:
            self._last_actual_pose_w = pose_w.copy()
            self._last_actual_pose_time_sec = pose_time_sec

        return fd_linear_w, fd_dt_sec

    def _read_actual_feedback_state(self) -> dict:
        actual_pose_w, actual_pose_time = self.get_eef_pose_world_state()
        actual_pose_time_sec = self._scalarize_time_value(actual_pose_time)

        qpos_6d, _ = self.get_qpos_state_6d()
        actual_qvel_6d, actual_qvel_time = self.get_qvel_state_6d()
        actual_qvel_time_sec = self._scalarize_time_value(actual_qvel_time)
        actual_twist_w, _ = self.get_eef_vel_world(
            q_6d=qpos_6d,
            qvel_6d=actual_qvel_6d,
        )

        actual_pose_fd_linear_w, actual_pose_fd_dt_sec = (
            self._compute_pose_fd_linear_velocity(
                actual_pose_w,
                actual_pose_time_sec,
            )
        )

        if actual_qvel_time_sec <= 0.0 and not self._warned_missing_qvel_feedback:
            print(
                "Warning: `/left/rm_driver/udp_joint_speed` has not produced a valid "
                "timestamp yet. `actual_twist_w` may stay zero because it is computed "
                "from qvel feedback via the Jacobian."
            )
            self._warned_missing_qvel_feedback = True

        pose_minus_qvel_time_sec = float("nan")
        if actual_pose_time_sec > 0.0 and actual_qvel_time_sec > 0.0:
            pose_minus_qvel_time_sec = actual_pose_time_sec - actual_qvel_time_sec

        return {
            "actual_pose_w": np.asarray(actual_pose_w, dtype=np.float64).reshape(7),
            "actual_twist_w": np.asarray(actual_twist_w, dtype=np.float64).reshape(6),
            "actual_qpos_6d": np.asarray(qpos_6d, dtype=np.float64).reshape(6),
            "actual_qvel_6d": np.asarray(actual_qvel_6d, dtype=np.float64).reshape(6),
            "actual_qvel_time_sec": float(actual_qvel_time_sec),
            "actual_pose_time_sec": float(actual_pose_time_sec),
            "actual_pose_fd_linear_w": np.asarray(
                actual_pose_fd_linear_w,
                dtype=np.float64,
            ).reshape(3),
            "actual_pose_fd_dt_sec": float(actual_pose_fd_dt_sec),
            "pose_minus_qvel_time_sec": float(pose_minus_qvel_time_sec),
        }

    @staticmethod
    def _servo_trace_vector_columns(prefix: str, size: int) -> list[str]:
        return [f"{prefix}_{idx}" for idx in range(size)]

    def _build_servo_loop_trace_fieldnames(self) -> list[str]:
        fieldnames = [
            "timestamp_perf_sec",
            "servo_trace_session",
            "trace_label",
            "servo_iteration",
            "applied_target_seq",
            "applied_target_iteration",
            "control_dt_sec",
            "raw_dt_sec",
            "online_adm_opt_contact_active",
            "rbf_contact_state",
            "online_adm_opt_alpha_c",
            "online_adm_opt_force_norm",
            "wrench_world_norm",
            "actual_minus_nominal_vise_linear_norm",
            "actual_minus_nominal_vise_angular_norm",
            "actual_minus_nominal_vise_6d_norm",
            "actual_minus_xc_linear_norm",
            "actual_minus_xc_angular_norm",
            "actual_minus_xc_6d_norm",
            "xc_minus_xd_linear_norm",
            "xc_minus_xd_angular_norm",
            "controller_minus_actual_twist_linear_norm",
            "controller_minus_actual_twist_angular_norm",
            "execution_velocity_compensation_linear_norm",
            "execution_velocity_compensation_angular_norm",
            "ik_fail",
            "servo_error",
        ]
        vector_specs = (
            ("actual_state_w", 6),
            ("nominal_vise_state_w", 6),
            ("actual_minus_nominal_vise", 6),
            ("controller_state_w", 6),
            ("desired_state_limited_w", 6),
            ("actual_minus_xc", 6),
            ("xc_minus_xd", 6),
            ("actual_twist_w", 6),
            ("controller_twist_w", 6),
            ("controller_minus_actual_twist", 6),
            ("raw_target_velocity_cmd", 6),
            ("target_velocity_cmd", 6),
            ("execution_velocity_compensation", 6),
            ("execution_error_compensation_integral", 6),
            ("wrench_world", 6),
            ("k_target", 6),
            ("k_applied", 6),
            ("online_adm_opt_delta_k", 6),
            ("online_adm_opt_delta_d", 6),
            ("online_adm_opt_k_applied", 6),
            ("online_adm_opt_d_applied", 6),
        )
        for prefix, size in vector_specs:
            fieldnames.extend(self._servo_trace_vector_columns(prefix, size))
        return fieldnames

    def _init_servo_loop_trace(self) -> None:
        if not self.servo_loop_trace_enabled:
            return
        if self.servo_loop_trace_path is None or str(self.servo_loop_trace_path) == "":
            self.servo_loop_trace_enabled = False
            return

        path = Path(self.servo_loop_trace_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._servo_trace_file = open(
            path,
            "w",
            newline="",
            encoding="utf-8",
            buffering=1,
        )
        self._servo_trace_writer = csv.DictWriter(
            self._servo_trace_file,
            fieldnames=self._build_servo_loop_trace_fieldnames(),
        )
        self._servo_trace_writer.writeheader()

    @staticmethod
    def _servo_trace_vec(value, size: int) -> np.ndarray:
        try:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
        except Exception:
            arr = np.zeros(0, dtype=np.float64)
        if arr.size < size:
            padded = np.zeros(size, dtype=np.float64)
            padded[: arr.size] = arr
            return padded
        return arr[:size].astype(np.float64, copy=False)

    def _write_servo_loop_trace(self, servo_info: dict) -> None:
        if not self.servo_loop_trace_enabled or self._servo_trace_writer is None:
            return
        servo_iteration = int(servo_info.get("servo_iteration", 0))
        if servo_iteration % self.servo_loop_trace_decimation != 0:
            return

        try:
            actual_pose_w = self._servo_trace_vec(servo_info.get("actual_pose_w"), 7)
            actual_state_w = (
                np.zeros(6, dtype=np.float64)
                if np.linalg.norm(actual_pose_w[3:]) <= 1e-12
                else _pose_wxyz_to_state(actual_pose_w)
            )
            nominal_vise_pose_w = np.asarray(
                self.nominal_vise_pose_w,
                dtype=np.float64,
            ).reshape(7)
            nominal_vise_state_w = _pose_wxyz_to_state(nominal_vise_pose_w)
            controller_state_w = self._servo_trace_vec(
                servo_info.get("controller_state_w"),
                6,
            )
            desired_state_limited_w = self._servo_trace_vec(
                servo_info.get("desired_state_limited_w"),
                6,
            )
            actual_twist_w = self._servo_trace_vec(
                servo_info.get("actual_twist_w"),
                6,
            )
            controller_twist_w = self._servo_trace_vec(
                servo_info.get("controller_twist_w"),
                6,
            )
            actual_minus_nominal_vise = actual_state_w - nominal_vise_state_w
            actual_minus_xc = actual_state_w - controller_state_w
            xc_minus_xd = controller_state_w - desired_state_limited_w
            controller_minus_actual_twist = controller_twist_w - actual_twist_w
            execution_velocity_compensation = self._servo_trace_vec(
                servo_info.get("execution_velocity_compensation"),
                6,
            )
            wrench_world = self._servo_trace_vec(servo_info.get("wrench_world"), 6)

            row = {
                "timestamp_perf_sec": float(time.perf_counter()),
                "servo_trace_session": int(self._servo_trace_session_index),
                "trace_label": str(self.servo_loop_trace_label),
                "servo_iteration": servo_iteration,
                "applied_target_seq": int(servo_info.get("applied_target_seq", 0)),
                "applied_target_iteration": int(
                    servo_info.get("applied_target_iteration", 0)
                ),
                "control_dt_sec": float(servo_info.get("control_dt_sec", 0.0)),
                "raw_dt_sec": float(servo_info.get("raw_dt_sec", 0.0)),
                "online_adm_opt_contact_active": int(
                    bool(servo_info.get("online_adm_opt_contact_active", False))
                ),
                "rbf_contact_state": int(bool(servo_info.get("rbf_contact_state", False))),
                "online_adm_opt_alpha_c": float(
                    servo_info.get("online_adm_opt_alpha_c", 0.0)
                ),
                "online_adm_opt_force_norm": float(
                    servo_info.get("online_adm_opt_force_norm", 0.0)
                ),
                "wrench_world_norm": float(np.linalg.norm(wrench_world)),
                "actual_minus_nominal_vise_linear_norm": float(
                    np.linalg.norm(actual_minus_nominal_vise[:3])
                ),
                "actual_minus_nominal_vise_angular_norm": float(
                    np.linalg.norm(actual_minus_nominal_vise[3:])
                ),
                "actual_minus_nominal_vise_6d_norm": float(
                    np.linalg.norm(actual_minus_nominal_vise)
                ),
                "actual_minus_xc_linear_norm": float(np.linalg.norm(actual_minus_xc[:3])),
                "actual_minus_xc_angular_norm": float(np.linalg.norm(actual_minus_xc[3:])),
                "actual_minus_xc_6d_norm": float(np.linalg.norm(actual_minus_xc)),
                "xc_minus_xd_linear_norm": float(np.linalg.norm(xc_minus_xd[:3])),
                "xc_minus_xd_angular_norm": float(np.linalg.norm(xc_minus_xd[3:])),
                "controller_minus_actual_twist_linear_norm": float(
                    np.linalg.norm(controller_minus_actual_twist[:3])
                ),
                "controller_minus_actual_twist_angular_norm": float(
                    np.linalg.norm(controller_minus_actual_twist[3:])
                ),
                "execution_velocity_compensation_linear_norm": float(
                    np.linalg.norm(execution_velocity_compensation[:3])
                ),
                "execution_velocity_compensation_angular_norm": float(
                    np.linalg.norm(execution_velocity_compensation[3:])
                ),
                "ik_fail": int(bool(servo_info.get("ik_fail", False))),
                "servo_error": str(servo_info.get("servo_error", "")),
            }

            vector_values = {
                "actual_state_w": actual_state_w,
                "nominal_vise_state_w": nominal_vise_state_w,
                "actual_minus_nominal_vise": actual_minus_nominal_vise,
                "controller_state_w": controller_state_w,
                "desired_state_limited_w": desired_state_limited_w,
                "actual_minus_xc": actual_minus_xc,
                "xc_minus_xd": xc_minus_xd,
                "actual_twist_w": actual_twist_w,
                "controller_twist_w": controller_twist_w,
                "controller_minus_actual_twist": controller_minus_actual_twist,
                "raw_target_velocity_cmd": self._servo_trace_vec(
                    servo_info.get("raw_target_velocity_cmd"),
                    6,
                ),
                "target_velocity_cmd": self._servo_trace_vec(
                    servo_info.get("target_velocity_cmd"),
                    6,
                ),
                "execution_velocity_compensation": execution_velocity_compensation,
                "execution_error_compensation_integral": self._servo_trace_vec(
                    servo_info.get("execution_error_compensation_integral"),
                    6,
                ),
                "wrench_world": wrench_world,
                "k_target": self._servo_trace_vec(servo_info.get("k_target"), 6),
                "k_applied": self._servo_trace_vec(servo_info.get("k_applied"), 6),
                "online_adm_opt_delta_k": self._servo_trace_vec(
                    servo_info.get("online_adm_opt_delta_k"),
                    6,
                ),
                "online_adm_opt_delta_d": self._servo_trace_vec(
                    servo_info.get("online_adm_opt_delta_d"),
                    6,
                ),
                "online_adm_opt_k_applied": self._servo_trace_vec(
                    servo_info.get("online_adm_opt_k_applied"),
                    6,
                ),
                "online_adm_opt_d_applied": self._servo_trace_vec(
                    servo_info.get("online_adm_opt_d_applied"),
                    6,
                ),
            }
            for prefix, values in vector_values.items():
                for idx, value in enumerate(np.asarray(values, dtype=np.float64).reshape(6)):
                    row[f"{prefix}_{idx}"] = float(value)

            with self._servo_trace_lock:
                self._servo_trace_writer.writerow(row)
        except Exception as exc:  # noqa: BLE001
            self.servo_loop_trace_enabled = False
            print(f"[servo_loop_trace] disabled after write failure: {exc}")

    def _close_servo_loop_trace(self) -> None:
        with self._servo_trace_lock:
            if self._servo_trace_file is None:
                return
            try:
                self._servo_trace_file.flush()
                self._servo_trace_file.close()
            finally:
                self._servo_trace_file = None
                self._servo_trace_writer = None

    def start_servo(self, *, sync_from_robot: bool = True) -> None:
        if sync_from_robot or not self._controller_initialized:
            self._sync_controller_state_from_robot(reset_timing=True)

        with self._servo_condition:
            thread_alive = self._servo_thread is not None and self._servo_thread.is_alive()
            if thread_alive:
                return

            self._servo_stop_event.clear()
            self._servo_running = True
            self._target_velocity_cmd.fill(0.0)
            self._target_velocity_seq += 1
            self._latest_applied_target_seq = self._target_velocity_seq
            self._latest_applied_target_iteration = 0
            self._servo_iteration = 0
            self._servo_trace_session_index += 1
            self._servo_dt_records.clear()
            self._last_actual_pose_w = None
            self._last_actual_pose_time_sec = None
            feedback_state = self._read_actual_feedback_state()
            self._latest_feedback_state_for_compensation = self._copy_feedback_state(
                feedback_state
            )
            self._latest_servo_info = self._build_servo_info(
                servo_iteration=0,
                applied_target_seq=self._latest_applied_target_seq,
                applied_target_iteration=0,
                target_velocity_cmd=self._target_velocity_cmd.copy(),
                raw_target_velocity_cmd=self._target_velocity_cmd.copy(),
                execution_velocity_compensation=np.zeros(6, dtype=np.float64),
                execution_error_compensation_integral=self.execution_error_compensation_integral.copy(),
                command_pose_w=_state_to_pose_wxyz(self.xd),
                actual_pose_w=feedback_state["actual_pose_w"],
                actual_twist_w=feedback_state["actual_twist_w"],
                actual_qpos_6d=feedback_state["actual_qpos_6d"],
                target_joint_6d=np.zeros(6, dtype=np.float64),
                actual_qvel_6d=feedback_state["actual_qvel_6d"],
                actual_qvel_time_sec=feedback_state["actual_qvel_time_sec"],
                actual_pose_time_sec=feedback_state["actual_pose_time_sec"],
                actual_pose_fd_linear_w=feedback_state["actual_pose_fd_linear_w"],
                actual_pose_fd_dt_sec=feedback_state["actual_pose_fd_dt_sec"],
                pose_minus_qvel_time_sec=feedback_state["pose_minus_qvel_time_sec"],
                wrench_world=self.ctrl_f_ext_filtered.copy(),
                ik_fail=False,
                raw_dt=0.0,
                control_dt=0.0,
                error=None,
                desired_state_raw=self.xd.copy(),
                desired_state_limited=self.xd.copy(),
                controller_state=self.eef_dn_controller.x_c.copy(),
                controller_twist=self.eef_dn_controller.x_c_dot.copy(),
                k_target=self._target_kd.copy(),
                k_applied=np.diag(self.eef_dn_controller.Kd).copy(),
                if_change_k=self._if_change_k_active,
                target_translation_clip_m=0.0,
                target_rotation_clip_rad=0.0,
                translational_speed_clip_active=False,
                rotational_speed_clip_active=False,
                rbf_debug=self.rbf_admittance_compensator.last_info,
            )
            self._servo_thread = threading.Thread(
                target=self._servo_loop,
                name="rl_env_servo",
                daemon=True,
            )
            self._servo_thread.start()

    def stop_servo(self, *, timeout_sec: float = 1.0) -> None:
        with self._servo_condition:
            self._target_velocity_cmd.fill(0.0)
            self._target_velocity_seq += 1
            thread = self._servo_thread
            self._servo_stop_event.set()
            self._servo_condition.notify_all()

        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_sec)

        with self._servo_condition:
            if thread is None or not thread.is_alive():
                self._servo_thread = None
                self._servo_running = False
            self._servo_condition.notify_all()

    def set_target_velocity(self, velocity_cmd) -> int:
        velocity_cmd = np.asarray(velocity_cmd, dtype=np.float64).reshape(
            self.control_action_dim
        )
        if np.any(~np.isfinite(velocity_cmd)):
            raise ValueError("`velocity_cmd` contains NaN or Inf values.")

        velocity_cmd = self._clip_velocity_action(velocity_cmd)

        with self._servo_condition:
            self._target_velocity_cmd = velocity_cmd.copy()
            self._target_velocity_seq += 1
            target_seq = int(self._target_velocity_seq)
            self._servo_condition.notify_all()
            return target_seq

    def get_latest_servo_info(self) -> dict:
        with self._servo_condition:
            return self._copy_servo_info(self._latest_servo_info)

    @property
    def servo_running(self) -> bool:
        with self._servo_condition:
            return bool(self._servo_running)

    def _servo_loop(self) -> None:
        last_tick = time.perf_counter()
        next_tick = last_tick + self.admittance_dt

        try:
            while not self._servo_stop_event.is_set():
                if not self._sleep_until(next_tick, stop_event=self._servo_stop_event):
                    break

                tick = time.perf_counter()
                raw_dt = max(tick - last_tick, 1e-6)
                control_dt = min(raw_dt, self.servo_dt_clip_sec)
                self.eef_dn_controller.dt = control_dt

                with self._servo_condition:
                    target_velocity_cmd_local = self._target_velocity_cmd.copy()
                    target_seq = int(self._target_velocity_seq)
                    target_kd = self._target_kd.copy()
                    target_dd = self._target_dd.copy()
                    if_change_k_active = bool(self._if_change_k_active)
                    feedback_state_for_transform = self._copy_feedback_state(
                        self._latest_feedback_state_for_compensation
                    )
                    previous_command_pose_w = (
                        None
                        if self._latest_servo_info.get("command_pose_w") is None
                        else np.asarray(
                            self._latest_servo_info["command_pose_w"],
                            dtype=np.float64,
                        ).copy()
                    )

                target_velocity_cmd_world, rot_world_from_local = (
                    self._policy_velocity_local_to_world(
                        target_velocity_cmd_local,
                        feedback_state=feedback_state_for_transform,
                    )
                )
                if self.execution_error_compensation_mode == "input_velocity":
                    execution_velocity_compensation_world = (
                        self._compute_execution_velocity_compensation(
                            feedback_state=self._latest_feedback_state_for_compensation,
                            previous_command_pose_w=previous_command_pose_w,
                            dt=control_dt,
                        )
                    )
                else:
                    execution_velocity_compensation_world = np.zeros(
                        6,
                        dtype=np.float64,
                    )
                execution_velocity_compensation_local = _rotate_spatial_to_local(
                    rot_world_from_local,
                    execution_velocity_compensation_world,
                )
                compensated_target_velocity_cmd_local = (
                    target_velocity_cmd_local + execution_velocity_compensation_local
                )
                if self.execution_error_compensation_clip_to_action_range:
                    compensated_target_velocity_cmd_local = self._clip_velocity_action(
                        compensated_target_velocity_cmd_local
                    )
                wrench_world = self._get_wrench_world_filtered_clean()
                self.ctrl_f_ext_filtered = (
                    self.ctrl_alpha * wrench_world
                    + (1.0 - self.ctrl_alpha) * self.ctrl_f_ext_filtered
                )
                if feedback_state_for_transform is None:
                    rbf_k_applied = target_kd.copy()
                    rbf_d_applied = target_dd.copy()
                    rbf_dxd_correction_local = np.zeros(6, dtype=np.float64)
                    rbf_debug = self.rbf_admittance_compensator.last_info
                else:
                    (
                        rbf_k_applied,
                        rbf_d_applied,
                        rbf_dxd_correction_local,
                        rbf_debug,
                    ) = (
                        self.rbf_admittance_compensator.compute(
                            nominal_k=target_kd,
                            nominal_d=target_dd,
                            desired_twist_local=compensated_target_velocity_cmd_local,
                            actual_pose_w=feedback_state_for_transform["actual_pose_w"],
                            actual_twist_w=feedback_state_for_transform["actual_twist_w"],
                            wrench_world=self.ctrl_f_ext_filtered,
                            control_dt=control_dt,
                        )
                    )
                if (
                    self.admittance_compensation_mode == "rbf"
                    and self.rbf_admittance_compensator.apply_to_control
                ):
                    compensated_target_velocity_cmd_local = (
                        compensated_target_velocity_cmd_local
                        + np.asarray(
                            rbf_dxd_correction_local,
                            dtype=np.float64,
                        ).reshape(6)
                    )
                    compensated_target_velocity_cmd_local = self._clip_velocity_action(
                        compensated_target_velocity_cmd_local
                    )
                compensated_target_velocity_cmd = _rotate_spatial_to_world(
                    rot_world_from_local,
                    compensated_target_velocity_cmd_local,
                )
                opt_k_applied, opt_d_applied, opt_debug = (
                    self._compute_online_admittance_optimized_gains(
                        target_kd=target_kd,
                        target_dd=target_dd,
                        compensated_target_velocity_cmd=compensated_target_velocity_cmd,
                        wrench_world=self.ctrl_f_ext_filtered,
                        tick=tick,
                    )
                )
                control_kd = (
                    opt_k_applied
                    if (
                        self.admittance_compensation_mode == "online_admittance_opt"
                        and self.online_admittance_opt_enabled
                        and self.online_admittance_opt_apply_to_control
                    )
                    else rbf_k_applied
                    if (
                        self.admittance_compensation_mode == "rbf"
                        and self.rbf_admittance_compensator.apply_to_control
                    )
                    else target_kd
                )
                control_dd = (
                    opt_d_applied
                    if (
                        self.admittance_compensation_mode == "online_admittance_opt"
                        and self.online_admittance_opt_enabled
                        and self.online_admittance_opt_apply_to_control
                    )
                    else rbf_d_applied
                    if (
                        self.admittance_compensation_mode == "rbf"
                        and self.rbf_admittance_compensator.apply_to_control
                    )
                    else target_dd
                )
                rbf_debug = dict(rbf_debug)
                rbf_debug.update(opt_debug)
                rbf_debug["admittance_compensation_mode"] = (
                    self.admittance_compensation_mode
                )
                self.eef_dn_controller.set_gains(kd=control_kd, dd=control_dd)

                desired_acc = (
                    compensated_target_velocity_cmd - self.dxd_prev
                ) / control_dt
                self.dxd_prev = compensated_target_velocity_cmd.copy()
                raw_target_state = self.xd + compensated_target_velocity_cmd * control_dt
                self.xd = raw_target_state.copy()

                ik_fail = False
                error_message = None
                command_pose_w = None
                target_joint_6d = np.zeros(6, dtype=np.float64)
                limited_target = raw_target_state.copy()

                try:
                    compliant_state, limited_target = self.eef_dn_controller.forward(
                        x_d=self.xd,
                        F_ext=self.ctrl_f_ext_filtered,
                        x_d_dot=compensated_target_velocity_cmd,
                        x_d_ddot=desired_acc,
                    )
                    self.xd = limited_target.copy()
                    self.dxd = compensated_target_velocity_cmd.copy()
                    controller_twist_for_compensation = (
                        self.eef_dn_controller.x_c_dot.copy()
                    )
                    if self.execution_error_compensation_mode == "controller_output":
                        execution_velocity_compensation_world = (
                            self._compute_execution_velocity_compensation(
                                feedback_state=feedback_state_for_transform,
                                controller_state_w=compliant_state,
                                controller_twist_w=controller_twist_for_compensation,
                                dt=control_dt,
                            )
                        )
                        compliant_command_state = (
                            compliant_state
                            + execution_velocity_compensation_world * control_dt
                        )
                    else:
                        compliant_command_state = compliant_state
                    command_pose_w = _state_to_pose_wxyz(compliant_command_state)

                    command_pose_b = self.pose_world_to_base_wxyz(command_pose_w)
                    command_tcp_pose_b = _translate_pose_along_local_z_wxyz(
                        command_pose_b,
                        -self.tcp_to_eef_offset_z_m,
                    )
                    target_joint_6d, _ = self._resolve_target_joint_6d_for_base_pose(
                        target_pose_b=command_tcp_pose_b,
                        prune_by_limits=self.command_prune_by_limits,
                        fk_validation_position_tolerance=(
                            self.command_fk_validation_position_tolerance
                        ),
                        fk_validation_rotation_tolerance=(
                            self.command_fk_validation_rotation_tolerance
                        ),
                    )
                    self.move_arm_joints_canfd_6d(
                        target_joint_6d,
                        follow=self.command_follow,
                        expand=self.command_expand,
                    )
                except RuntimeError as exc:
                    ik_fail = True
                    error_message = str(exc)
                    self.dxd.fill(0.0)
                    self.dxd_prev.fill(0.0)
                    with self._servo_condition:
                        self._target_velocity_cmd.fill(0.0)
                        self._target_velocity_seq += 1
                    self._sync_controller_state_from_robot(reset_timing=False)
                    target_velocity_cmd_local = np.zeros(6, dtype=np.float64)
                    target_velocity_cmd_world = np.zeros(6, dtype=np.float64)
                    compensated_target_velocity_cmd = np.zeros(6, dtype=np.float64)
                    compensated_target_velocity_cmd_local = np.zeros(
                        6,
                        dtype=np.float64,
                    )
                    execution_velocity_compensation_world = np.zeros(
                        6,
                        dtype=np.float64,
                    )
                    execution_velocity_compensation_local = np.zeros(
                        6,
                        dtype=np.float64,
                    )
                    command_pose_w = None
                    rbf_k_applied = self.default_kd.copy()
                    rbf_d_applied = self.default_dd.copy()
                    rbf_debug = self.rbf_admittance_compensator.last_info

                feedback_state = self._read_actual_feedback_state()
                self._latest_feedback_state_for_compensation = self._copy_feedback_state(
                    feedback_state
                )
                actual_pose_w = feedback_state["actual_pose_w"]
                actual_twist_w = feedback_state["actual_twist_w"]
                controller_state = self.eef_dn_controller.x_c.copy()
                controller_twist = self.eef_dn_controller.x_c_dot.copy()
                target_translation_clip_m = float(
                    np.linalg.norm(raw_target_state[:3] - limited_target[:3])
                )
                target_rotation_clip_rad = float(
                    np.linalg.norm(raw_target_state[3:] - limited_target[3:])
                )
                translational_speed_clip_active = bool(
                    np.any(
                        np.abs(controller_twist[:3])
                        >= (
                            self.admittance_max_translational_speed_mps
                            - 1e-6
                        )
                    )
                )
                rotational_speed_clip_active = bool(
                    np.any(
                        np.abs(controller_twist[3:])
                        >= (
                            self.admittance_max_rotational_speed_radps
                            - 1e-6
                        )
                    )
                )
                servo_info = self._build_servo_info(
                    servo_iteration=0,
                    applied_target_seq=target_seq,
                    applied_target_iteration=0,
                    target_velocity_cmd=compensated_target_velocity_cmd,
                    raw_target_velocity_cmd=target_velocity_cmd_local,
                    execution_velocity_compensation=execution_velocity_compensation_world,
                    execution_error_compensation_integral=self.execution_error_compensation_integral.copy(),
                    command_pose_w=command_pose_w,
                    actual_pose_w=actual_pose_w,
                    actual_twist_w=actual_twist_w,
                    actual_qpos_6d=feedback_state["actual_qpos_6d"],
                    target_joint_6d=target_joint_6d,
                    actual_qvel_6d=feedback_state["actual_qvel_6d"],
                    actual_qvel_time_sec=feedback_state["actual_qvel_time_sec"],
                    actual_pose_time_sec=feedback_state["actual_pose_time_sec"],
                    actual_pose_fd_linear_w=feedback_state["actual_pose_fd_linear_w"],
                    actual_pose_fd_dt_sec=feedback_state["actual_pose_fd_dt_sec"],
                    pose_minus_qvel_time_sec=feedback_state["pose_minus_qvel_time_sec"],
                    wrench_world=self.ctrl_f_ext_filtered.copy(),
                    ik_fail=ik_fail,
                    raw_dt=raw_dt,
                    control_dt=control_dt,
                    error=error_message,
                    desired_state_raw=raw_target_state,
                    desired_state_limited=limited_target,
                    controller_state=controller_state,
                    controller_twist=controller_twist,
                    k_target=target_kd,
                    k_applied=np.diag(self.eef_dn_controller.Kd).copy(),
                    if_change_k=if_change_k_active,
                    target_translation_clip_m=target_translation_clip_m,
                    target_rotation_clip_rad=target_rotation_clip_rad,
                    translational_speed_clip_active=translational_speed_clip_active,
                    rotational_speed_clip_active=rotational_speed_clip_active,
                    rbf_debug=rbf_debug,
                )

                with self._servo_condition:
                    self._servo_iteration += 1
                    servo_iteration = int(self._servo_iteration)
                    self._latest_applied_target_seq = target_seq
                    self._latest_applied_target_iteration = servo_iteration
                    servo_info["servo_iteration"] = servo_iteration
                    servo_info["applied_target_seq"] = target_seq
                    servo_info["applied_target_iteration"] = servo_iteration
                    self._latest_servo_info = servo_info
                    self._servo_dt_records.append(
                        (servo_iteration, float(control_dt), float(raw_dt))
                    )
                    self._servo_condition.notify_all()

                self._write_servo_loop_trace(servo_info)
                self.last_action_dxd = target_velocity_cmd_local.copy()
                last_tick = tick
                next_tick += self.admittance_dt
                if next_tick <= tick:
                    missed_steps = int((tick - next_tick) // self.admittance_dt) + 1
                    next_tick += missed_steps * self.admittance_dt
        except Exception as exc:
            with self._servo_condition:
                latest_info = self._copy_servo_info(self._latest_servo_info)
                latest_info["servo_error"] = str(exc)
                latest_info["ik_fail"] = True
                self._latest_servo_info = latest_info
                self._servo_running = False
                self._servo_condition.notify_all()
        finally:
            with self._servo_condition:
                self._servo_running = False
                self._servo_thread = None
                self._servo_condition.notify_all()

    def _wait_for_target_velocity_applied(
        self,
        target_seq: int,
        *,
        timeout_sec: float,
    ) -> int:
        deadline = time.perf_counter() + timeout_sec
        with self._servo_condition:
            while True:
                if self._latest_applied_target_seq >= target_seq:
                    return int(self._latest_applied_target_iteration)
                if not self._servo_running:
                    raise RuntimeError("Servo loop is not running.")

                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    raise TimeoutError(
                        "Timed out while waiting for the servo loop to apply "
                        "the target velocity."
                    )
                self._servo_condition.wait(timeout=remaining)

    def _wait_for_servo_iteration(
        self,
        target_iteration: int,
        *,
        timeout_sec: float,
    ) -> None:
        deadline = time.perf_counter() + timeout_sec
        with self._servo_condition:
            while True:
                if self._servo_iteration >= target_iteration:
                    return
                if not self._servo_running:
                    raise RuntimeError("Servo loop is not running.")

                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    raise TimeoutError(
                        "Timed out while waiting for the servo loop to reach "
                        f"iteration {target_iteration}."
                    )
                self._servo_condition.wait(timeout=remaining)

    def _collect_servo_dt_samples(
        self,
        *,
        start_iteration: int,
        end_iteration: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        with self._servo_condition:
            control_dt = [
                record[1]
                for record in self._servo_dt_records
                if start_iteration <= record[0] <= end_iteration
            ]
            raw_dt = [
                record[2]
                for record in self._servo_dt_records
                if start_iteration <= record[0] <= end_iteration
            ]

        return (
            np.asarray(control_dt, dtype=np.float64),
            np.asarray(raw_dt, dtype=np.float64),
        )

    def _build_servo_info(
        self,
        *,
        servo_iteration: int,
        applied_target_seq: int,
        applied_target_iteration: int,
        target_velocity_cmd,
        raw_target_velocity_cmd,
        execution_velocity_compensation,
        execution_error_compensation_integral,
        command_pose_w,
        actual_pose_w,
        actual_twist_w,
        actual_qpos_6d,
        target_joint_6d,
        actual_qvel_6d,
        actual_qvel_time_sec: float,
        actual_pose_time_sec: float,
        actual_pose_fd_linear_w,
        actual_pose_fd_dt_sec: float,
        pose_minus_qvel_time_sec: float,
        wrench_world,
        ik_fail: bool,
        raw_dt: float,
        control_dt: float,
        error: str | None,
        desired_state_raw,
        desired_state_limited,
        controller_state,
        controller_twist,
        k_target,
        k_applied,
        if_change_k: bool,
        target_translation_clip_m: float,
        target_rotation_clip_rad: float,
        translational_speed_clip_active: bool,
        rotational_speed_clip_active: bool,
        rbf_debug: dict | None,
    ) -> dict:
        rbf_debug = (
            {} if rbf_debug is None else self._copy_servo_info(dict(rbf_debug))
        )
        return {
            "servo_iteration": int(servo_iteration),
            "applied_target_seq": int(applied_target_seq),
            "applied_target_iteration": int(applied_target_iteration),
            "target_velocity_cmd": np.asarray(
                target_velocity_cmd,
                dtype=np.float64,
            ).reshape(6),
            "raw_target_velocity_cmd": np.asarray(
                raw_target_velocity_cmd,
                dtype=np.float64,
            ).reshape(6),
            "execution_velocity_compensation": np.asarray(
                execution_velocity_compensation,
                dtype=np.float64,
            ).reshape(6),
            "execution_error_compensation_integral": np.asarray(
                (
                    self.execution_error_compensation_integral
                    if execution_error_compensation_integral is None
                    else execution_error_compensation_integral
                ),
                dtype=np.float64,
            ).reshape(6),
            "command_pose_w": (
                None
                if command_pose_w is None
                else np.asarray(command_pose_w, dtype=np.float64).reshape(7)
            ),
            "actual_pose_w": (
                np.zeros(7, dtype=np.float64)
                if actual_pose_w is None
                else np.asarray(actual_pose_w, dtype=np.float64).reshape(7)
            ),
            "actual_twist_w": (
                np.zeros(6, dtype=np.float64)
                if actual_twist_w is None
                else np.asarray(actual_twist_w, dtype=np.float64).reshape(6)
            ),
            "actual_qpos_6d": np.asarray(
                actual_qpos_6d,
                dtype=np.float64,
            ).reshape(6),
            "target_joint_6d": np.asarray(
                target_joint_6d,
                dtype=np.float64,
            ).reshape(6),
            "actual_qvel_6d": np.asarray(
                actual_qvel_6d,
                dtype=np.float64,
            ).reshape(6),
            "actual_qvel_time_sec": float(actual_qvel_time_sec),
            "actual_pose_time_sec": float(actual_pose_time_sec),
            "actual_pose_fd_linear_w": np.asarray(
                actual_pose_fd_linear_w,
                dtype=np.float64,
            ).reshape(3),
            "actual_pose_fd_dt_sec": float(actual_pose_fd_dt_sec),
            "pose_minus_qvel_time_sec": float(pose_minus_qvel_time_sec),
            "wrench_world": np.asarray(wrench_world, dtype=np.float64).reshape(6),
            "desired_state_raw_w": np.asarray(
                desired_state_raw,
                dtype=np.float64,
            ).reshape(6),
            "desired_state_limited_w": np.asarray(
                desired_state_limited,
                dtype=np.float64,
            ).reshape(6),
            "controller_state_w": np.asarray(
                controller_state,
                dtype=np.float64,
            ).reshape(6),
            "controller_twist_w": np.asarray(
                controller_twist,
                dtype=np.float64,
            ).reshape(6),
            "k_target": np.asarray(k_target, dtype=np.float64).reshape(6),
            "k_applied": np.asarray(k_applied, dtype=np.float64).reshape(6),
            "if_change_k": bool(if_change_k),
            "target_translation_clip_m": float(target_translation_clip_m),
            "target_rotation_clip_rad": float(target_rotation_clip_rad),
            "translational_speed_clip_active": bool(
                translational_speed_clip_active
            ),
            "rotational_speed_clip_active": bool(rotational_speed_clip_active),
            "ik_fail": bool(ik_fail),
            "raw_dt_sec": float(raw_dt),
            "control_dt_sec": float(control_dt),
            "servo_error": error,
            **rbf_debug,
        }

    def _copy_servo_info(self, servo_info: dict) -> dict:
        copied = {}
        for key, value in servo_info.items():
            if isinstance(value, np.ndarray):
                copied[key] = value.copy()
            else:
                copied[key] = value
        return copied

    def _get_single_frame(self) -> np.ndarray:
        pose_w, _ = self.get_eef_pose_world_state()
        eef_rot_world_from_local = quat2mat_wxyz(pose_w[3:])
        vise_pose_w = np.asarray(self.vise_pose_w, dtype=np.float64).reshape(7)

        true_pos_err_world = pose_w[:3] - vise_pose_w[:3]
        obs_pos_err = _rotate_vec_to_local(
            eef_rot_world_from_local,
            true_pos_err_world,
        )
        rot_pose = quat2mat_wxyz(pose_w[3:])
        rot_vise = quat2mat_wxyz(vise_pose_w[3:])
        rot_err = rot_vise.T @ rot_pose
        obs_euler_err, _ = mat2eul(rot_err)
        obs_euler_err = _rotate_vec_to_local(
            eef_rot_world_from_local,
            obs_euler_err,
        )
        # 训练环境里观测速度使用的是导纳控制器内部状态 `x_c_dot`，
        # 而不是由当前关节速度经雅可比映射得到的末端实测速度。
        # 同时，`env_warp_fc_tcnhf2.py` 会把速度表达在当前 EEF 局部系，
        # 因此这里也在取观测时做同样的坐标变换。
        twist_world = np.asarray(
            self.eef_dn_controller.x_c_dot,
            dtype=np.float64,
        ).reshape(6)
        twist_local = _rotate_spatial_to_local(
            eef_rot_world_from_local,
            twist_world,
        )
        wrench_world = np.asarray(
            self.wrench_world_filtered_clean,
            dtype=np.float64,
        ).reshape(6)
        wrench_local = _rotate_spatial_to_local(
            eef_rot_world_from_local,
            wrench_world,
        )

        obs_pos_err_scaled = obs_pos_err * self.scale_pos
        obs_euler_err_scaled = obs_euler_err * self.scale_ori
        twist_local_scaled = twist_local * self.scale_vel
        wrench_local_scaled = wrench_local * self.scale_wrench

        single_obs = np.concatenate(
            [
                obs_pos_err_scaled,
                obs_euler_err_scaled,
                twist_local_scaled,
                wrench_local_scaled,
            ]
        ).astype(np.float64, copy=False)
        single_obs = np.nan_to_num(single_obs, nan=0.0)
        return np.clip(single_obs, -5.0, 5.0)

    def get_observation(self, *, flatten: bool = True, dtype=np.float64) -> np.ndarray:
        """
        获取当前历史观测。

        参数说明：
        - `flatten=True`：返回一维扁平向量，形状为 `[history_len * single_obs_dim]`
        - `flatten=False`：返回二维历史矩阵，形状为 `[history_len, single_obs_dim]`
        """
        if not self.obs_history:
            frame = self._get_single_frame()
            for _ in range(self.history_len):
                self.obs_history.append(frame.copy())

        obs_matrix = np.stack(list(self.obs_history), axis=0).astype(dtype, copy=False)
        if flatten:
            return obs_matrix.reshape(-1)
        return obs_matrix

    def refresh_observation_history(
        self,
        *,
        flatten: bool = True,
        dtype=np.float64,
    ) -> np.ndarray:
        """
        用当前真实状态刷新整段历史观测。

        这个方法适合真机上的“定点探测”场景：
        当机械臂被外部 blocking 位姿命令移动到一个新位置后，
        可以调用本函数把历史窗口全部重置为当前位置对应的单帧观测，
        这样策略推理就不会混入上一个探测点的旧历史。
        """
        current_frame = self._get_single_frame()
        self.obs_history.clear()
        for _ in range(self.history_len):
            self.obs_history.append(current_frame.copy())
        return self.get_observation(flatten=flatten, dtype=dtype)

    def close(self):
        """退出前尽量保持当前位置，再关闭 ROS 资源。"""
        try:
            self.stop_servo()
            self.stop_and_hold()
        except Exception as exc:
            print(f"[RLEnv.close] stop_and_hold failed: {exc}")
        finally:
            self._close_servo_loop_trace()
            super().close()

    @property
    def wrench_world_filtered_clean(self) -> np.ndarray:
        """当前 world 系滤波六维力减去 TCP 系静态偏置后的结果。"""
        return self._get_wrench_world_filtered_clean()

    @property
    def wrench_tcp_filtered_clean(self) -> np.ndarray:
        """当前 TCP 系滤波六维力减去 TCP 系静态偏置后的结果。"""
        wrench_tcp, _ = self.get_wrench_tcp_filtered_state()
        wrench_tcp = np.asarray(wrench_tcp, dtype=np.float64).reshape(6)
        return wrench_tcp - self.wrench_bias_tcp

    @property
    def wrench_world_flittered_clean(self) -> np.ndarray:
        """兼容旧拼写，等价于 `wrench_world_filtered_clean`。"""
        return self.wrench_world_filtered_clean
