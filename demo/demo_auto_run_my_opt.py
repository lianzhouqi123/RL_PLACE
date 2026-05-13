import argparse
import copy
import csv
import time
import traceback
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rclpy
from scipy.optimize import minimize

import demo_auto_run_baseline_paper as baseline
from developsuit.env.rl_env_rbf_comp2 import _pose_wxyz_to_state


PROJECT_ROOT = baseline.PROJECT_ROOT

DEFAULT_RESULT_DIR = PROJECT_ROOT / "result" / "my_opt_paper_1"
DEFAULT_AUTO_DIR = DEFAULT_RESULT_DIR / "auto_run_my_opt"
DEFAULT_BASELINE_ACTOR_PATH = PROJECT_ROOT / "result" / "142" / "actor_best.pth"
DEFAULT_POLICY_ARCH = "tcn"
DEFAULT_MLP_HISTORY_LEN = 1
DEFAULT_TCN_HISTORY_LEN = 8
DEFAULT_MLP_HIDDEN_DIM = 256
DEFAULT_NUM_EVALS = 20
DEFAULT_RANDOM_SEED = 7
PRE_RL_INSERT_POSE_W = np.array(
    [0.047, -0.680, -0.203, 0.64085638, 0.29883624, 0.64085638, -0.29883624],
    dtype=np.float64,
)
PRE_RL_POS_RDM_RANGE = np.array(
    [
        [-0.04, 0.04],
        [-0.04, 0.04],
        [0.05, 0.06],
        [3.0 / 180.0 * np.pi, 3.0 / 180.0 * np.pi],
    ],
    dtype=np.float64,
)

DEFAULT_ENABLE_MY_OPT = True
DEFAULT_OPTIMIZE_PERIOD_SEC = 0.05
DEFAULT_HORIZON_SEC = 0.20
DEFAULT_OPT_DT = 0.01
DEFAULT_CONTACT_ON_THRESHOLD = 5.0
DEFAULT_CONTACT_OFF_THRESHOLD = 1.0
DEFAULT_CONTACT_ON_STEPS = 10
DEFAULT_CONTACT_OFF_STEPS = 50
DEFAULT_ALPHA_ON_RATE = 0.1
DEFAULT_ALPHA_OFF_RATE = 0.04

DEFAULT_W_E = 1.5
DEFAULT_W_V = 1.0
DEFAULT_W_A = 5
DEFAULT_W_T = 2.0
DEFAULT_DELTA_REGULARIZATION = 1.0e-5
DEFAULT_DELTA_RATE_REGULARIZATION = 1.0e-4
DEFAULT_TIME_WEIGHT_MODE = "linear"
DEFAULT_Q_E = [1.0, 1.0, 1.0, 0.4, 0.4, 0.4]
DEFAULT_Q_V = [1.0, 1.0, 1.0, 0.4, 0.4, 0.4]
DEFAULT_Q_A = [1.0, 1.0, 1.0, 0.4, 0.4, 0.4]
DEFAULT_F_SAFE = [15.0, 15.0, 15.0, 5.0, 5.0, 5.0]
DEFAULT_ENABLE_FORCE_CLIP = False
DEFAULT_FORCE_CLIP = [30.0, 30.0, 30.0, 8.0, 8.0, 8.0]

DEFAULT_DELTA_K_MIN = [-30.0] * 6
DEFAULT_DELTA_K_MAX = [30.0] * 6
DEFAULT_DELTA_D_MIN = [-80.0] * 6
DEFAULT_DELTA_D_MAX = [80.0] * 6
DEFAULT_DELTA_ETA_STEP_MAX = [3.0] * 6 + [8.0] * 6
DEFAULT_K_MIN = [40.0] * 6
DEFAULT_K_MAX = [220.0] * 6
DEFAULT_D_MIN = [120.0] * 6
DEFAULT_D_MAX = [600.0] * 6
DEFAULT_OPT_MAXITER = 30
DEFAULT_OPT_METHOD = "L-BFGS-B"
DEFAULT_ENABLE_FORCE_SAFETY_GATE = False  # 接触力超过F_safe的方向禁止正向增大刚度delta_K，提升真机安全性。
DEFAULT_ENABLE_DELTA_ETA_STEP_LIMIT = False  # 是否限制相邻优化窗口delta_K/delta_D的单次变化量。
DEFAULT_ENABLE_CONTACT_GATE = False  # 是否用接触状态平滑调节alpha_c；False时alpha_c恒为1。
DEFAULT_APPLY_COMPENSATION_ONLY_DURING_CONTACT = True  # 是否仅在接触状态下施加/优化delta_K和delta_D补偿。

DEFAULT_ENABLE_FREE_SPACE_TRACKING_COMPENSATION = False
DEFAULT_TRACKING_COMPENSATION_GAIN = [20.8, 20.8, 20.8, 0, .0, .0]
DEFAULT_TRACKING_COMPENSATION_DAMPING_GAIN = [5.3, 5.3, 5.3, 0, .0, .0]
DEFAULT_TRACKING_COMPENSATION_INTEGRAL_GAIN = [00.0, 00.0, 00.0, 0, .0, .0]
DEFAULT_TRACKING_COMPENSATION_INTEGRAL_LIMIT = [100., 100., 100., 0, .0, .0]
DEFAULT_TRACKING_COMPENSATION_INTEGRAL_LEAK = 0.2
DEFAULT_TRACKING_COMPENSATION_MAX = [20., 20., 20., 1., 1., 1.]
DEFAULT_ENABLE_ACTUAL_XC_TRANSLATION_PLOT = False
DEFAULT_ENABLE_FORCE_XYZ_PLOT = True
DEFAULT_ENABLE_SERVO_LOOP_TRACE = True
DEFAULT_SERVO_LOOP_TRACE_DECIMATION = 1
DEFAULT_ENABLE_FINAL_NOMINAL_RESET = True
DEFAULT_FINAL_RESET_DELAY_SEC = 2.0
DEFAULT_VISE_POSE_XY_RANDOM_RADIUS_MIN = 0.00
DEFAULT_VISE_POSE_XY_RANDOM_RADIUS = 0.005


def _vec(value, size: int, name: str, *, positive: bool = False, nonnegative: bool = False):
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        arr = np.full(size, float(arr[0]), dtype=np.float64)
    if arr.size != size:
        raise ValueError(f"`{name}` must be scalar or length-{size}, got {arr.size}.")
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"`{name}` contains NaN or Inf.")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"`{name}` must be strictly positive.")
    if nonnegative and np.any(arr < 0.0):
        raise ValueError(f"`{name}` must be non-negative.")
    return arr.astype(np.float64, copy=True)


def _list6(value, name: str):
    return [float(item) for item in _vec(value, 6, name)]


def _list12(value, name: str):
    return [float(item) for item in _vec(value, 12, name)]


def normalize_quat_wxyz(quat) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    quat_norm = float(np.linalg.norm(quat))
    if quat_norm <= 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    quat = quat / quat_norm
    if quat[0] < 0.0:
        quat = -quat
    return quat


def quat_multiply_wxyz(q1, q2) -> np.ndarray:
    q1 = np.asarray(q1, dtype=np.float64).reshape(4)
    q2 = np.asarray(q2, dtype=np.float64).reshape(4)
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def sample_weighted_cone_tilt(rng, angle_range_rad) -> float:
    angle_range_rad = np.asarray(angle_range_rad, dtype=np.float64).reshape(2)
    low_max = float(angle_range_rad[0])
    high_max = float(angle_range_rad[1])
    if high_max <= low_max:
        return float(rng.uniform(0.0, max(low_max, 0.0)))
    low_span = max(low_max, 0.0)
    high_span = high_max - low_max
    total_weight = low_span + 2.0 * high_span
    if total_weight <= 1e-12:
        return 0.0
    selector = float(rng.uniform(0.0, total_weight))
    if selector < low_span:
        return float(rng.uniform(0.0, low_max))
    return float(rng.uniform(low_max, high_max))


def sample_pre_rl_random_pose(rng) -> dict:
    pos_noise = np.array(
        [
            rng.uniform(PRE_RL_POS_RDM_RANGE[0, 0], PRE_RL_POS_RDM_RANGE[0, 1]),
            rng.uniform(PRE_RL_POS_RDM_RANGE[1, 0], PRE_RL_POS_RDM_RANGE[1, 1]),
            rng.uniform(PRE_RL_POS_RDM_RANGE[2, 0], PRE_RL_POS_RDM_RANGE[2, 1]),
        ],
        dtype=np.float64,
    )
    tilt_angle = sample_weighted_cone_tilt(rng, PRE_RL_POS_RDM_RANGE[3])
    azimuth = float(rng.uniform(0.0, 359.5 / 180.0 * np.pi))
    q_noise = np.array(
        [
            np.cos(tilt_angle / 2.0),
            np.sin(tilt_angle / 2.0) * np.cos(azimuth),
            np.sin(tilt_angle / 2.0) * np.sin(azimuth),
            0.0,
        ],
        dtype=np.float64,
    )
    q_new = normalize_quat_wxyz(
        quat_multiply_wxyz(q_noise, PRE_RL_INSERT_POSE_W[3:7])
    )
    target_pose_w = np.concatenate(
        [PRE_RL_INSERT_POSE_W[:3] + pos_noise, q_new],
        axis=0,
    )
    return {
        "target_eef_pose_w": [float(value) for value in target_pose_w],
        "pos_noise": [float(value) for value in pos_noise],
        "tilt_deg": float(np.rad2deg(tilt_angle)),
        "azimuth_deg": float(np.rad2deg(azimuth)),
    }


def _summary(values) -> dict:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0, "mean": None, "max": None, "min": None, "std": None}
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
        "std": float(np.std(arr)),
    }


@dataclass
class MyOptParams:
    enabled: bool = DEFAULT_ENABLE_MY_OPT
    horizon_sec: float = DEFAULT_HORIZON_SEC
    dt: float = DEFAULT_OPT_DT
    optimize_period_sec: float = DEFAULT_OPTIMIZE_PERIOD_SEC
    contact_on_threshold: float = DEFAULT_CONTACT_ON_THRESHOLD
    contact_off_threshold: float = DEFAULT_CONTACT_OFF_THRESHOLD
    contact_on_steps: int = DEFAULT_CONTACT_ON_STEPS
    contact_off_steps: int = DEFAULT_CONTACT_OFF_STEPS
    alpha_on_rate: float = DEFAULT_ALPHA_ON_RATE
    alpha_off_rate: float = DEFAULT_ALPHA_OFF_RATE
    w_e: float = DEFAULT_W_E
    w_v: float = DEFAULT_W_V
    w_a: float = DEFAULT_W_A
    w_t: float = DEFAULT_W_T
    delta_regularization: float = DEFAULT_DELTA_REGULARIZATION
    delta_rate_regularization: float = DEFAULT_DELTA_RATE_REGULARIZATION
    time_weight_mode: str = DEFAULT_TIME_WEIGHT_MODE
    q_e: np.ndarray | None = None
    q_v: np.ndarray | None = None
    q_a: np.ndarray | None = None
    f_safe: np.ndarray | None = None
    enable_force_clip: bool = DEFAULT_ENABLE_FORCE_CLIP
    force_clip: np.ndarray | None = None
    delta_K_min: np.ndarray | None = None
    delta_K_max: np.ndarray | None = None
    delta_D_min: np.ndarray | None = None
    delta_D_max: np.ndarray | None = None
    delta_eta_step_max: np.ndarray | None = None
    K_min: np.ndarray | None = None
    K_max: np.ndarray | None = None
    D_min: np.ndarray | None = None
    D_max: np.ndarray | None = None
    opt_maxiter: int = DEFAULT_OPT_MAXITER
    opt_method: str = DEFAULT_OPT_METHOD
    enable_force_safety_gate: bool = DEFAULT_ENABLE_FORCE_SAFETY_GATE
    enable_delta_eta_step_limit: bool = DEFAULT_ENABLE_DELTA_ETA_STEP_LIMIT
    enable_contact_gate: bool = DEFAULT_ENABLE_CONTACT_GATE
    apply_compensation_only_during_contact: bool = (
        DEFAULT_APPLY_COMPENSATION_ONLY_DURING_CONTACT
    )
    ftol: float = 1.0e-6
    eps: float = 1.0e-9

    @property
    def horizon_steps(self) -> int:
        return max(1, int(np.ceil(float(self.horizon_sec) / float(self.dt))))

    @property
    def optimize_interval_steps(self) -> int:
        return max(1, int(np.ceil(float(self.optimize_period_sec) / float(self.dt))))


def _normalise_params(params: MyOptParams) -> MyOptParams:
    params = copy.copy(params)
    params.enabled = bool(params.enabled)
    params.horizon_sec = max(float(params.horizon_sec), 1e-6)
    params.dt = max(float(params.dt), 1e-6)
    params.optimize_period_sec = max(float(params.optimize_period_sec), 0.0)
    params.contact_on_threshold = max(float(params.contact_on_threshold), 0.0)
    params.contact_off_threshold = min(
        max(float(params.contact_off_threshold), 0.0),
        params.contact_on_threshold,
    )
    params.contact_on_steps = max(1, int(params.contact_on_steps))
    params.contact_off_steps = max(1, int(params.contact_off_steps))
    params.alpha_on_rate = max(float(params.alpha_on_rate), 0.0)
    params.alpha_off_rate = max(float(params.alpha_off_rate), 0.0)
    params.w_e = max(float(params.w_e), 0.0)
    params.w_v = max(float(params.w_v), 0.0)
    params.w_a = max(float(params.w_a), 0.0)
    params.w_t = max(float(params.w_t), 0.0)
    params.delta_regularization = max(float(params.delta_regularization), 0.0)
    params.delta_rate_regularization = max(
        float(params.delta_rate_regularization),
        0.0,
    )
    params.time_weight_mode = str(params.time_weight_mode).strip().lower()
    if params.time_weight_mode not in {"linear", "ones"}:
        raise ValueError("`time_weight_mode` must be 'linear' or 'ones'.")
    params.q_e = _vec(DEFAULT_Q_E if params.q_e is None else params.q_e, 6, "q_e", nonnegative=True)
    params.q_v = _vec(DEFAULT_Q_V if params.q_v is None else params.q_v, 6, "q_v", nonnegative=True)
    params.q_a = _vec(DEFAULT_Q_A if params.q_a is None else params.q_a, 6, "q_a", nonnegative=True)
    params.f_safe = _vec(DEFAULT_F_SAFE if params.f_safe is None else params.f_safe, 6, "f_safe", nonnegative=True)
    params.enable_force_clip = bool(params.enable_force_clip)
    if params.enable_force_clip:
        params.force_clip = _vec(
            DEFAULT_FORCE_CLIP if params.force_clip is None else params.force_clip,
            6,
            "force_clip",
            nonnegative=True,
        )
    else:
        params.force_clip = None
    params.delta_K_min = _vec(DEFAULT_DELTA_K_MIN if params.delta_K_min is None else params.delta_K_min, 6, "delta_K_min")
    params.delta_K_max = _vec(DEFAULT_DELTA_K_MAX if params.delta_K_max is None else params.delta_K_max, 6, "delta_K_max")
    params.delta_D_min = _vec(DEFAULT_DELTA_D_MIN if params.delta_D_min is None else params.delta_D_min, 6, "delta_D_min")
    params.delta_D_max = _vec(DEFAULT_DELTA_D_MAX if params.delta_D_max is None else params.delta_D_max, 6, "delta_D_max")
    params.delta_eta_step_max = _vec(
        DEFAULT_DELTA_ETA_STEP_MAX if params.delta_eta_step_max is None else params.delta_eta_step_max,
        12,
        "delta_eta_step_max",
        nonnegative=True,
    )
    params.K_min = _vec(DEFAULT_K_MIN if params.K_min is None else params.K_min, 6, "K_min", positive=True)
    params.K_max = _vec(DEFAULT_K_MAX if params.K_max is None else params.K_max, 6, "K_max", positive=True)
    params.D_min = _vec(DEFAULT_D_MIN if params.D_min is None else params.D_min, 6, "D_min", positive=True)
    params.D_max = _vec(DEFAULT_D_MAX if params.D_max is None else params.D_max, 6, "D_max", positive=True)
    if np.any(params.K_min > params.K_max) or np.any(params.D_min > params.D_max):
        raise ValueError("K/D min bounds must be <= max bounds.")
    if np.any(params.delta_K_min > params.delta_K_max) or np.any(params.delta_D_min > params.delta_D_max):
        raise ValueError("delta K/D min bounds must be <= max bounds.")
    params.opt_maxiter = max(1, int(params.opt_maxiter))
    params.enable_force_safety_gate = bool(params.enable_force_safety_gate)
    params.enable_delta_eta_step_limit = bool(params.enable_delta_eta_step_limit)
    params.enable_contact_gate = bool(params.enable_contact_gate)
    params.apply_compensation_only_during_contact = bool(
        params.apply_compensation_only_during_contact
    )
    params.ftol = max(float(params.ftol), 1e-12)
    params.eps = max(float(params.eps), 1e-12)
    return params


def _predict_cost(delta_eta, *, e_current, edot_current, force_buffer, K_RL, D_RL, M_diag, alpha_c, delta_eta_prev, params: MyOptParams) -> float:
    delta_eta = np.asarray(delta_eta, dtype=np.float64).reshape(12)
    delta_K = delta_eta[:6]
    delta_D = delta_eta[6:]
    K_app = np.clip(K_RL + float(alpha_c) * delta_K, params.K_min, params.K_max)
    D_app = np.clip(D_RL + float(alpha_c) * delta_D, params.D_min, params.D_max)
    e = np.asarray(e_current, dtype=np.float64).reshape(6).copy()
    edot = np.asarray(edot_current, dtype=np.float64).reshape(6).copy()
    inv_M = 1.0 / np.maximum(M_diag, params.eps)
    total = 0.0
    dt = float(params.dt)

    # Record & replay: F_ext is the measured fixed input sequence. We do not fit
    # an environment contact model, and ||F_replay|| is not part of the objective
    # because it is constant with respect to delta_K/delta_D.
    for idx, wrench in enumerate(np.asarray(force_buffer, dtype=np.float64).reshape(-1, 6)):
        e_ddot = (wrench - D_app * edot - K_app * e) * inv_M
        edot = edot + e_ddot * dt
        e = e + edot * dt
        time_weight = (float(idx + 1) * dt) if params.time_weight_mode == "linear" else 1.0
        total += time_weight * (
            params.w_e * float(np.linalg.norm(params.q_e * e))
            + params.w_v * float(np.linalg.norm(params.q_v * edot))
            + params.w_a * float(np.linalg.norm(params.q_a * e_ddot))
        )
    # Terminal position error discourages excessively soft gains that only
    # reduce velocity/contact oscillation while leaving a large final offset.
    total += params.w_t * float(np.linalg.norm(params.q_e * e))
    total += params.delta_regularization * float(np.dot(delta_eta, delta_eta))
    rate_delta = delta_eta - np.asarray(delta_eta_prev, dtype=np.float64).reshape(12)
    total += params.delta_rate_regularization * float(np.dot(rate_delta, rate_delta))
    return float(total)


def _applied_gains(K_RL, D_RL, delta_eta, alpha_c, params: MyOptParams) -> tuple[np.ndarray, np.ndarray]:
    delta_eta = np.asarray(delta_eta, dtype=np.float64).reshape(12)
    K_app = np.clip(
        np.asarray(K_RL, dtype=np.float64).reshape(6) + float(alpha_c) * delta_eta[:6],
        params.K_min,
        params.K_max,
    )
    D_app = np.clip(
        np.asarray(D_RL, dtype=np.float64).reshape(6) + float(alpha_c) * delta_eta[6:],
        params.D_min,
        params.D_max,
    )
    return K_app, D_app


def optimize_admittance_residual(
    e_current,
    edot_current,
    force_buffer,
    K_RL,
    D_RL,
    M_diag,
    delta_eta_prev,
    alpha_c,
    contact_active,
    params,
) -> tuple[np.ndarray, dict]:
    params = _normalise_params(params)
    e_current = _vec(e_current, 6, "e_current")
    edot_current = _vec(edot_current, 6, "edot_current")
    K_RL = _vec(K_RL, 6, "K_RL", positive=True)
    D_RL = _vec(D_RL, 6, "D_RL", positive=True)
    M_diag = _vec(M_diag, 6, "M_diag", positive=True)
    delta_eta_prev = _vec(delta_eta_prev, 12, "delta_eta_prev")
    force_buffer = np.asarray(force_buffer, dtype=np.float64).reshape(-1, 6)
    if np.any(~np.isfinite(force_buffer)):
        raise ValueError("`force_buffer` contains NaN or Inf.")

    alpha_c = float(np.clip(alpha_c, 0.0, 1.0))
    H = int(params.horizon_steps)
    force_norm = float(np.linalg.norm(force_buffer[-1])) if force_buffer.shape[0] else 0.0
    cost_before = _predict_cost(
        delta_eta_prev,
        e_current=e_current,
        edot_current=edot_current,
        force_buffer=force_buffer[-H:] if force_buffer.shape[0] else np.zeros((0, 6)),
        K_RL=K_RL,
        D_RL=D_RL,
        M_diag=M_diag,
        alpha_c=alpha_c,
        delta_eta_prev=delta_eta_prev,
        params=params,
    ) if force_buffer.shape[0] >= H else float("nan")

    def debug(**extra):
        delta_eta_new = np.asarray(extra.get("delta_eta_new", delta_eta_prev), dtype=np.float64).reshape(12)
        K_app, D_app = _applied_gains(K_RL, D_RL, delta_eta_new, alpha_c, params)
        base = {
            "optimize_enabled": False,
            "success": False,
            "cost_before": cost_before,
            "cost_after": cost_before,
            "delta_eta_prev": delta_eta_prev.copy(),
            "delta_eta_candidate": delta_eta_prev.copy(),
            "delta_eta_new": delta_eta_new.copy(),
            "K_app": K_app.copy(),
            "D_app": D_app.copy(),
            "alpha_c": float(alpha_c),
            "contact_active": bool(contact_active),
            "force_norm": float(force_norm),
            "reason_if_skipped": "",
            "iterations": 0,
            "nfev": 0,
        }
        base.update(extra)
        return base

    if not bool(params.enabled):
        return delta_eta_prev.copy(), debug(reason_if_skipped="disabled")
    if not bool(contact_active):
        return delta_eta_prev.copy(), debug(reason_if_skipped="inactive_contact")
    if force_buffer.shape[0] < H:
        return delta_eta_prev.copy(), debug(reason_if_skipped="buffer_not_ready")
    if alpha_c <= 1e-6:
        return delta_eta_prev.copy(), debug(reason_if_skipped="alpha_zero")

    replay = force_buffer[-H:].copy()
    if params.force_clip is not None:
        replay = np.clip(
            replay,
            -params.force_clip.reshape(1, 6),
            params.force_clip.reshape(1, 6),
        )
    force_current = replay[-1]

    lower_K = params.delta_K_min.copy()
    upper_K = params.delta_K_max.copy()
    lower_D = params.delta_D_min.copy()
    upper_D = params.delta_D_max.copy()

    lower_K = np.maximum(lower_K, (params.K_min - K_RL) / max(alpha_c, params.eps))
    upper_K = np.minimum(upper_K, (params.K_max - K_RL) / max(alpha_c, params.eps))
    lower_D = np.maximum(lower_D, (params.D_min - D_RL) / max(alpha_c, params.eps))
    upper_D = np.minimum(upper_D, (params.D_max - D_RL) / max(alpha_c, params.eps))

    # Force safety gate: when a force/torque direction is already unsafe, do
    # not allow the optimizer to increase stiffness along that direction.
    unsafe_force = np.abs(force_current) > params.f_safe
    if bool(params.enable_force_safety_gate):
        upper_K[unsafe_force] = np.minimum(upper_K[unsafe_force], 0.0)

    lower = np.concatenate([lower_K, lower_D], axis=0)
    upper = np.concatenate([upper_K, upper_D], axis=0)
    if np.any(lower > upper):
        clipped_prev = np.clip(delta_eta_prev, np.minimum(lower, upper), np.maximum(lower, upper))
        return clipped_prev, debug(
            reason_if_skipped="invalid_bounds",
            delta_eta_new=clipped_prev,
            delta_eta_candidate=clipped_prev,
        )

    active = upper > lower + 1e-12
    if not np.any(active):
        fixed = np.clip(delta_eta_prev, lower, upper)
        return fixed, debug(
            optimize_enabled=True,
            success=True,
            reason_if_skipped="all_bounds_fixed",
            delta_eta_candidate=fixed,
            delta_eta_new=fixed,
        )

    def full_from_active(x):
        full = np.clip(delta_eta_prev, lower, upper)
        full[active] = np.asarray(x, dtype=np.float64).reshape(-1)
        return np.clip(full, lower, upper)

    def objective_active(x):
        return _predict_cost(
            full_from_active(x),
            e_current=e_current,
            edot_current=edot_current,
            force_buffer=replay,
            K_RL=K_RL,
            D_RL=D_RL,
            M_diag=M_diag,
            alpha_c=alpha_c,
            delta_eta_prev=delta_eta_prev,
            params=params,
        )

    x0_full = np.clip(delta_eta_prev, lower, upper)
    opt_result = minimize(
        objective_active,
        x0_full[active],
        method=str(params.opt_method),
        bounds=list(zip(lower[active], upper[active])),
        options={"maxiter": int(params.opt_maxiter), "ftol": float(params.ftol), "disp": False},
    )

    if opt_result.x is None:
        candidate = x0_full.copy()
    else:
        candidate = full_from_active(opt_result.x)
    if bool(params.enable_force_safety_gate):
        candidate[:6][unsafe_force] = np.minimum(candidate[:6][unsafe_force], 0.0)
    candidate = np.clip(candidate, lower, upper)
    if bool(params.enable_delta_eta_step_limit):
        step = np.clip(
            candidate - delta_eta_prev,
            -params.delta_eta_step_max,
            params.delta_eta_step_max,
        )
    else:
        step = candidate - delta_eta_prev
    delta_eta_new = np.clip(delta_eta_prev + step, lower, upper)
    K_app, D_app = _applied_gains(K_RL, D_RL, delta_eta_new, alpha_c, params)
    safe = (
        np.all(K_app >= params.K_min - 1e-9)
        and np.all(K_app <= params.K_max + 1e-9)
        and np.all(D_app >= params.D_min - 1e-9)
        and np.all(D_app <= params.D_max + 1e-9)
    )
    cost_after = _predict_cost(
        delta_eta_new,
        e_current=e_current,
        edot_current=edot_current,
        force_buffer=replay,
        K_RL=K_RL,
        D_RL=D_RL,
        M_diag=M_diag,
        alpha_c=alpha_c,
        delta_eta_prev=delta_eta_prev,
        params=params,
    )

    if (not bool(opt_result.success)) or (not safe) or (not np.isfinite(cost_after)):
        reason = "optimizer_failed" if not bool(opt_result.success) else "unsafe_or_nan"
        return delta_eta_prev.copy(), debug(
            optimize_enabled=True,
            success=False,
            cost_after=cost_before,
            delta_eta_candidate=candidate,
            delta_eta_new=delta_eta_prev,
            reason_if_skipped=reason,
            iterations=int(getattr(opt_result, "nit", 0)),
            nfev=int(getattr(opt_result, "nfev", 0)),
        )

    return delta_eta_new.copy(), debug(
        optimize_enabled=True,
        success=True,
        cost_after=cost_after,
        delta_eta_candidate=candidate,
        delta_eta_new=delta_eta_new,
        reason_if_skipped="optimized",
        iterations=int(getattr(opt_result, "nit", 0)),
        nfev=int(getattr(opt_result, "nfev", 0)),
    )


class ShortHorizonAdmittanceResidualController:
    def __init__(self, params: MyOptParams):
        self.params = _normalise_params(params)
        self.force_buffer: list[np.ndarray] = []
        self.e_buffer: list[np.ndarray] = []
        self.edot_buffer: list[np.ndarray] = []
        self.delta_eta_prev = np.zeros(12, dtype=np.float64)
        self.alpha_c = 0.0
        self.contact_active = False
        self.contact_on_counter = 0
        self.contact_off_counter = 0
        self.steps_since_opt = 0
        self.last_debug = self._empty_debug()

    def reset(self):
        self.force_buffer.clear()
        self.e_buffer.clear()
        self.edot_buffer.clear()
        self.delta_eta_prev.fill(0.0)
        self.alpha_c = 0.0
        self.contact_active = False
        self.contact_on_counter = 0
        self.contact_off_counter = 0
        self.steps_since_opt = 0
        self.last_debug = self._empty_debug()

    def _empty_debug(self):
        return {
            "online_adm_opt_enabled": bool(self.params.enabled),
            "online_adm_opt_apply_to_control": bool(self.params.enabled),
            "online_adm_opt_mode_active": True,
            "my_opt_force_safety_gate_enabled": bool(self.params.enable_force_safety_gate),
            "my_opt_delta_eta_step_limit_enabled": bool(self.params.enable_delta_eta_step_limit),
            "my_opt_contact_gate_enabled": bool(self.params.enable_contact_gate),
            "my_opt_contact_only_compensation_enabled": bool(
                self.params.apply_compensation_only_during_contact
            ),
            "my_opt_contact_ok_for_compensation": False,
            "online_adm_opt_contact_active": False,
            "online_adm_opt_alpha_c": 0.0,
            "my_opt_alpha_c_raw": 0.0,
            "online_adm_opt_force_norm": 0.0,
            "online_adm_opt_force_buffer_samples": 0,
            "online_adm_opt_success": False,
            "online_adm_opt_status": "not_started",
            "online_adm_opt_objective": float("nan"),
            "online_adm_opt_baseline_objective": float("nan"),
            "online_adm_opt_iterations": 0,
            "online_adm_opt_nfev": 0,
            "online_adm_opt_delta_k": np.zeros(6, dtype=np.float64),
            "online_adm_opt_delta_d": np.zeros(6, dtype=np.float64),
            "online_adm_opt_k_applied": np.zeros(6, dtype=np.float64),
            "online_adm_opt_d_applied": np.zeros(6, dtype=np.float64),
        }

    def _trim_buffers(self):
        keep = max(self.params.horizon_steps * 3, self.params.horizon_steps + 1)
        del self.force_buffer[:-keep]
        del self.e_buffer[:-keep]
        del self.edot_buffer[:-keep]

    def _update_contact(self, force_norm: float):
        if force_norm >= self.params.contact_on_threshold:
            self.contact_on_counter += 1
            self.contact_off_counter = 0
        elif force_norm <= self.params.contact_off_threshold:
            self.contact_off_counter += 1
            self.contact_on_counter = 0
        else:
            self.contact_on_counter = 0
            self.contact_off_counter = 0
        if not self.contact_active and self.contact_on_counter >= self.params.contact_on_steps:
            self.contact_active = True
        if self.contact_active and self.contact_off_counter >= self.params.contact_off_steps:
            self.contact_active = False

        if not bool(self.params.enable_contact_gate):
            # Direct residual mode: contact state is still detected for logging
            # and optional contact-only application, but alpha itself is not
            # smoothed.
            self.alpha_c = 1.0
            return

        if self.contact_active:
            self.alpha_c = min(1.0, self.alpha_c + self.params.alpha_on_rate)
        else:
            self.alpha_c = max(0.0, self.alpha_c - self.params.alpha_off_rate)

    def step(self, *, K_RL, D_RL, M_diag, e_current, edot_current, wrench_world):
        K_RL = _vec(K_RL, 6, "K_RL", positive=True)
        D_RL = _vec(D_RL, 6, "D_RL", positive=True)
        M_diag = _vec(M_diag, 6, "M_diag", positive=True)
        e_current = _vec(e_current, 6, "e_current")
        edot_current = _vec(edot_current, 6, "edot_current")
        wrench_world = _vec(wrench_world, 6, "wrench_world")
        if self.params.force_clip is not None:
            wrench_world = np.clip(
                wrench_world,
                -self.params.force_clip,
                self.params.force_clip,
            )
        force_norm = float(np.linalg.norm(wrench_world))
        self._update_contact(force_norm)
        self.force_buffer.append(wrench_world.copy())
        self.e_buffer.append(e_current.copy())
        self.edot_buffer.append(edot_current.copy())
        self._trim_buffers()

        contact_ok_for_compensation = (
            self.contact_active
            or not bool(self.params.apply_compensation_only_during_contact)
        )
        alpha_apply = (
            self.alpha_c if contact_ok_for_compensation else 0.0
        )

        do_opt = (
            self.params.enabled
            and contact_ok_for_compensation
            and len(self.force_buffer) >= self.params.horizon_steps
            and self.steps_since_opt >= self.params.optimize_interval_steps - 1
        )
        if do_opt:
            delta_eta_new, info = optimize_admittance_residual(
                e_current=e_current,
                edot_current=edot_current,
                force_buffer=np.stack(self.force_buffer[-self.params.horizon_steps:], axis=0),
                K_RL=K_RL,
                D_RL=D_RL,
                M_diag=M_diag,
                delta_eta_prev=self.delta_eta_prev,
                alpha_c=alpha_apply,
                contact_active=contact_ok_for_compensation,
                params=self.params,
            )
            self.delta_eta_prev = delta_eta_new.copy()
            self.steps_since_opt = 0
        else:
            reason = (
                "disabled"
                if not self.params.enabled
                else "inactive_contact"
                if not contact_ok_for_compensation
                else "buffer_not_ready"
                if len(self.force_buffer) < self.params.horizon_steps
                else "waiting_period"
            )
            skip_params = copy.copy(self.params)
            skip_params.enabled = False
            _, info = optimize_admittance_residual(
                e_current=e_current,
                edot_current=edot_current,
                force_buffer=np.stack(self.force_buffer, axis=0) if self.force_buffer else np.zeros((0, 6)),
                K_RL=K_RL,
                D_RL=D_RL,
                M_diag=M_diag,
                delta_eta_prev=self.delta_eta_prev,
                alpha_c=alpha_apply,
                contact_active=contact_ok_for_compensation,
                params=skip_params,
            )
            info["reason_if_skipped"] = reason
            self.steps_since_opt += 1

        K_app, D_app = _applied_gains(K_RL, D_RL, self.delta_eta_prev, alpha_apply, self.params)
        info["K_app"] = K_app.copy()
        info["D_app"] = D_app.copy()
        info["alpha_c"] = float(alpha_apply)
        info["alpha_c_raw"] = float(self.alpha_c)
        info["contact_active"] = bool(self.contact_active)
        info["contact_ok_for_compensation"] = bool(contact_ok_for_compensation)
        info["force_norm"] = float(force_norm)
        info["force_buffer_samples"] = int(len(self.force_buffer))
        info["delta_eta_new"] = self.delta_eta_prev.copy()
        self.last_debug = self._to_env_debug(info)
        return K_app, D_app, self.last_debug

    def _to_env_debug(self, info: dict) -> dict:
        delta = np.asarray(info.get("delta_eta_new", self.delta_eta_prev), dtype=np.float64).reshape(12)
        return {
            "online_adm_opt_enabled": bool(self.params.enabled),
            "online_adm_opt_apply_to_control": bool(self.params.enabled),
            "online_adm_opt_mode_active": True,
            "my_opt_force_safety_gate_enabled": bool(self.params.enable_force_safety_gate),
            "my_opt_delta_eta_step_limit_enabled": bool(self.params.enable_delta_eta_step_limit),
            "my_opt_contact_gate_enabled": bool(self.params.enable_contact_gate),
            "my_opt_contact_only_compensation_enabled": bool(
                self.params.apply_compensation_only_during_contact
            ),
            "my_opt_contact_ok_for_compensation": bool(
                info.get("contact_ok_for_compensation", False)
            ),
            "online_adm_opt_contact_active": bool(info.get("contact_active", False)),
            "online_adm_opt_alpha_c": float(info.get("alpha_c", self.alpha_c)),
            "my_opt_alpha_c_raw": float(info.get("alpha_c_raw", self.alpha_c)),
            "online_adm_opt_force_norm": float(info.get("force_norm", 0.0)),
            "online_adm_opt_force_buffer_samples": int(info.get("force_buffer_samples", 0)),
            "online_adm_opt_success": bool(info.get("success", False)),
            "online_adm_opt_status": str(info.get("reason_if_skipped", "")),
            "online_adm_opt_objective": float(info.get("cost_after", np.nan)),
            "online_adm_opt_baseline_objective": float(info.get("cost_before", np.nan)),
            "online_adm_opt_iterations": int(info.get("iterations", 0)),
            "online_adm_opt_nfev": int(info.get("nfev", 0)),
            "online_adm_opt_delta_k": delta[:6].copy(),
            "online_adm_opt_delta_d": delta[6:].copy(),
            "online_adm_opt_k_applied": np.asarray(info.get("K_app", np.zeros(6)), dtype=np.float64).reshape(6).copy(),
            "online_adm_opt_d_applied": np.asarray(info.get("D_app", np.zeros(6)), dtype=np.float64).reshape(6).copy(),
            "my_opt_delta_eta_candidate": np.asarray(info.get("delta_eta_candidate", delta), dtype=np.float64).reshape(12).copy(),
            "my_opt_delta_eta_prev": np.asarray(info.get("delta_eta_prev", delta), dtype=np.float64).reshape(12).copy(),
        }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run RL policy with custom short-horizon record/replay admittance residual optimization."
    )
    parser.add_argument("--actor-path", type=Path, default=DEFAULT_BASELINE_ACTOR_PATH)
    parser.add_argument("--policy-arch", choices=("mlp", "tcn"), default=DEFAULT_POLICY_ARCH)
    parser.add_argument("--mlp-history-len", type=int, default=DEFAULT_MLP_HISTORY_LEN)
    parser.add_argument("--tcn-history-len", type=int, default=DEFAULT_TCN_HISTORY_LEN)
    parser.add_argument("--mlp-hidden-dim", type=int, default=DEFAULT_MLP_HIDDEN_DIM)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--auto-dir", type=Path, default=DEFAULT_AUTO_DIR)
    parser.add_argument("--num-evals", "--max-loops", dest="num_evals", type=int, default=DEFAULT_NUM_EVALS)
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--pre-reset-sleep-sec", type=float, default=baseline.DEFAULT_PRE_RESET_SLEEP_SEC)
    parser.add_argument("--sleep-between-steps-sec", type=float, default=baseline.DEFAULT_SLEEP_BETWEEN_STEPS_SEC)
    parser.add_argument("--reset-node-check-max-attempts", type=int, default=baseline.DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS)
    parser.add_argument("--reset-node-check-retry-delay-sec", type=float, default=baseline.DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC)
    parser.add_argument("--keep-going-on-rollout-failure", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument("--enable-my-opt", action=argparse.BooleanOptionalAction, default=DEFAULT_ENABLE_MY_OPT)
    parser.add_argument("--optimize-period-sec", type=float, default=DEFAULT_OPTIMIZE_PERIOD_SEC)
    parser.add_argument("--horizon-sec", type=float, default=DEFAULT_HORIZON_SEC)
    parser.add_argument("--opt-dt", type=float, default=DEFAULT_OPT_DT)
    parser.add_argument("--contact-on-threshold", type=float, default=DEFAULT_CONTACT_ON_THRESHOLD)
    parser.add_argument("--contact-off-threshold", type=float, default=DEFAULT_CONTACT_OFF_THRESHOLD)
    parser.add_argument("--contact-on-steps", type=int, default=DEFAULT_CONTACT_ON_STEPS)
    parser.add_argument("--contact-off-steps", type=int, default=DEFAULT_CONTACT_OFF_STEPS)
    parser.add_argument("--alpha-on-rate", type=float, default=DEFAULT_ALPHA_ON_RATE)
    parser.add_argument("--alpha-off-rate", type=float, default=DEFAULT_ALPHA_OFF_RATE)
    parser.add_argument("--w-e", type=float, default=DEFAULT_W_E)
    parser.add_argument("--w-v", type=float, default=DEFAULT_W_V)
    parser.add_argument("--w-a", type=float, default=DEFAULT_W_A)
    parser.add_argument("--w-t", type=float, default=DEFAULT_W_T)
    parser.add_argument("--delta-regularization", type=float, default=DEFAULT_DELTA_REGULARIZATION)
    parser.add_argument("--delta-rate-regularization", type=float, default=DEFAULT_DELTA_RATE_REGULARIZATION)
    parser.add_argument("--time-weight-mode", choices=("linear", "ones"), default=DEFAULT_TIME_WEIGHT_MODE)
    parser.add_argument("--Q-e", nargs="+", type=float, default=DEFAULT_Q_E)
    parser.add_argument("--Q-v", nargs="+", type=float, default=DEFAULT_Q_V)
    parser.add_argument("--Q-a", nargs="+", type=float, default=DEFAULT_Q_A)
    parser.add_argument("--F-safe", nargs="+", type=float, default=DEFAULT_F_SAFE)
    parser.add_argument(
        "--enable-force-clip",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_FORCE_CLIP,
        help="Enable clipping the force/torque replay sequence before my-opt optimization.",
    )
    parser.add_argument("--force-clip", nargs="+", type=float, default=DEFAULT_FORCE_CLIP)
    parser.add_argument("--delta-K-min", nargs="+", type=float, default=DEFAULT_DELTA_K_MIN)
    parser.add_argument("--delta-K-max", nargs="+", type=float, default=DEFAULT_DELTA_K_MAX)
    parser.add_argument("--delta-D-min", nargs="+", type=float, default=DEFAULT_DELTA_D_MIN)
    parser.add_argument("--delta-D-max", nargs="+", type=float, default=DEFAULT_DELTA_D_MAX)
    parser.add_argument("--delta-eta-step-max", nargs="+", type=float, default=DEFAULT_DELTA_ETA_STEP_MAX)
    parser.add_argument("--K-min", nargs="+", type=float, default=DEFAULT_K_MIN)
    parser.add_argument("--K-max", nargs="+", type=float, default=DEFAULT_K_MAX)
    parser.add_argument("--D-min", nargs="+", type=float, default=DEFAULT_D_MIN)
    parser.add_argument("--D-max", nargs="+", type=float, default=DEFAULT_D_MAX)
    parser.add_argument("--opt-maxiter", type=int, default=DEFAULT_OPT_MAXITER)
    parser.add_argument("--opt-method", choices=("L-BFGS-B", "SLSQP"), default=DEFAULT_OPT_METHOD)
    parser.add_argument(
        "--enable-force-safety-gate",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_FORCE_SAFETY_GATE,
        help=(
            "My-opt safety gate: when |F_i| > F_safe_i, forbid positive delta_K_i. "
            "Use --no-enable-force-safety-gate for a more baseline-like optimizer."
        ),
    )
    parser.add_argument(
        "--enable-delta-eta-step-limit",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_DELTA_ETA_STEP_LIMIT,
        help=(
            "My-opt smoothing: limit delta_eta change between optimization windows. "
            "Use --no-enable-delta-eta-step-limit to accept the optimizer result directly."
        ),
    )
    parser.add_argument(
        "--enable-contact-gate",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_CONTACT_GATE,
        help=(
            "My-opt alpha gate. When enabled, alpha_c ramps with the detected "
            "contact state; when disabled, alpha_c is set to 1.0."
        ),
    )
    parser.add_argument(
        "--apply-compensation-only-during-contact",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_APPLY_COMPENSATION_ONLY_DURING_CONTACT,
        help=(
            "When enabled, delta_K/delta_D are applied and optimized only while "
            "the detected contact state is active. When disabled, residuals can "
            "remain active outside contact according to alpha_c."
        ),
    )

    parser.add_argument("--enable-free-space-tracking-compensation", action=argparse.BooleanOptionalAction, default=DEFAULT_ENABLE_FREE_SPACE_TRACKING_COMPENSATION)
    parser.add_argument("--tracking-compensation-gain", nargs="+", type=float, default=DEFAULT_TRACKING_COMPENSATION_GAIN)
    parser.add_argument("--tracking-compensation-damping-gain", nargs="+", type=float, default=DEFAULT_TRACKING_COMPENSATION_DAMPING_GAIN)
    parser.add_argument("--tracking-compensation-integral-gain", nargs="+", type=float, default=DEFAULT_TRACKING_COMPENSATION_INTEGRAL_GAIN)
    parser.add_argument("--tracking-compensation-integral-limit", nargs="+", type=float, default=DEFAULT_TRACKING_COMPENSATION_INTEGRAL_LIMIT)
    parser.add_argument("--tracking-compensation-integral-leak", type=float, default=DEFAULT_TRACKING_COMPENSATION_INTEGRAL_LEAK)
    parser.add_argument("--tracking-compensation-max", nargs="+", type=float, default=DEFAULT_TRACKING_COMPENSATION_MAX)
    parser.add_argument(
        "--enable-actual-xc-translation-plot",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_ACTUAL_XC_TRANSLATION_PLOT,
        help=(
            "Save a matplotlib plot of x_actual - x_c translation errors "
            "after each rollout."
        ),
    )
    parser.add_argument(
        "--enable-force-xyz-plot",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_FORCE_XYZ_PLOT,
        help="Save a matplotlib plot of world-frame Fx/Fy/Fz after each rollout.",
    )
    parser.add_argument(
        "--enable-servo-loop-trace",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_SERVO_LOOP_TRACE,
        help=(
            "Record a servo/admittance-loop CSV with one row per logged servo "
            "tick. This is finer than the rollout shadow CSV, which is RL-step "
            "level."
        ),
    )
    parser.add_argument(
        "--servo-loop-trace-decimation",
        type=int,
        default=DEFAULT_SERVO_LOOP_TRACE_DECIMATION,
        help="Write every Nth servo tick when servo loop trace is enabled.",
    )
    parser.add_argument(
        "--enable-final-nominal-reset",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_FINAL_NOMINAL_RESET,
        help=(
            "After all evaluations finish, run one extra reset with nominal "
            "vise_pose_w and zero pre-RL randomization."
        ),
    )
    parser.add_argument("--vise-pose-xy-random-radius-min", type=float, default=DEFAULT_VISE_POSE_XY_RANDOM_RADIUS_MIN)
    parser.add_argument("--vise-pose-xy-random-radius", type=float, default=DEFAULT_VISE_POSE_XY_RANDOM_RADIUS)
    return parser.parse_args()


def make_runner_compatible_args(args):
    args.enable_rbf_correction = False
    args.enable_online_admittance_optimization = bool(args.enable_my_opt)
    args.rollout_csv_stem = baseline.DEFAULT_MY_OPT_ROLLOUT_CSV_STEM
    args.disable_rollout_objective = True
    args.evals_per_candidate = int(args.num_evals)
    args.rollouts_per_update = int(args.num_evals)
    args.reset_node_check_max_attempts = max(1, int(args.reset_node_check_max_attempts))
    args.reset_node_check_retry_delay_sec = max(float(args.reset_node_check_retry_delay_sec), 0.0)
    args.pre_reset_sleep_sec = max(float(args.pre_reset_sleep_sec), 0.0)
    args.sleep_between_steps_sec = max(float(args.sleep_between_steps_sec), 0.0)
    args.servo_loop_trace_decimation = max(
        1,
        int(args.servo_loop_trace_decimation),
    )
    args.vise_pose_xy_random_radius = max(float(args.vise_pose_xy_random_radius), 0.0)
    args.vise_pose_xy_random_radius_min = max(float(args.vise_pose_xy_random_radius_min), 0.0)
    if args.vise_pose_xy_random_radius <= 0.0:
        args.vise_pose_xy_random_radius_min = 0.0
    else:
        args.vise_pose_xy_random_radius_min = min(args.vise_pose_xy_random_radius_min, args.vise_pose_xy_random_radius)
    return args


def resolve_paths(args):
    args.actor_path = Path(args.actor_path)
    args.result_dir = Path(args.result_dir)
    args.auto_dir = args.result_dir / "auto_run_my_opt" if Path(args.auto_dir) == DEFAULT_AUTO_DIR else Path(args.auto_dir)
    args.summary_log_path = args.auto_dir / "my_opt_summary.csv"
    args.state_path = args.auto_dir / "my_opt_state.json"
    args.num_evals = max(1, int(args.num_evals))


def make_my_opt_params(args) -> MyOptParams:
    return _normalise_params(
        MyOptParams(
            enabled=bool(args.enable_my_opt),
            horizon_sec=float(args.horizon_sec),
            dt=float(args.opt_dt),
            optimize_period_sec=float(args.optimize_period_sec),
            contact_on_threshold=float(args.contact_on_threshold),
            contact_off_threshold=float(args.contact_off_threshold),
            contact_on_steps=int(args.contact_on_steps),
            contact_off_steps=int(args.contact_off_steps),
            alpha_on_rate=float(args.alpha_on_rate),
            alpha_off_rate=float(args.alpha_off_rate),
            w_e=float(args.w_e),
            w_v=float(args.w_v),
            w_a=float(args.w_a),
            w_t=float(args.w_t),
            delta_regularization=float(args.delta_regularization),
            delta_rate_regularization=float(args.delta_rate_regularization),
            time_weight_mode=str(args.time_weight_mode),
            q_e=_vec(args.Q_e, 6, "Q_e", nonnegative=True),
            q_v=_vec(args.Q_v, 6, "Q_v", nonnegative=True),
            q_a=_vec(args.Q_a, 6, "Q_a", nonnegative=True),
            f_safe=_vec(args.F_safe, 6, "F_safe", nonnegative=True),
            enable_force_clip=bool(args.enable_force_clip),
            force_clip=(
                _vec(args.force_clip, 6, "force_clip", nonnegative=True)
                if bool(args.enable_force_clip)
                else None
            ),
            delta_K_min=_vec(args.delta_K_min, 6, "delta_K_min"),
            delta_K_max=_vec(args.delta_K_max, 6, "delta_K_max"),
            delta_D_min=_vec(args.delta_D_min, 6, "delta_D_min"),
            delta_D_max=_vec(args.delta_D_max, 6, "delta_D_max"),
            delta_eta_step_max=_vec(args.delta_eta_step_max, 12, "delta_eta_step_max", nonnegative=True),
            K_min=_vec(args.K_min, 6, "K_min", positive=True),
            K_max=_vec(args.K_max, 6, "K_max", positive=True),
            D_min=_vec(args.D_min, 6, "D_min", positive=True),
            D_max=_vec(args.D_max, 6, "D_max", positive=True),
            opt_maxiter=int(args.opt_maxiter),
            opt_method=str(args.opt_method),
            enable_force_safety_gate=bool(args.enable_force_safety_gate),
            enable_delta_eta_step_limit=bool(args.enable_delta_eta_step_limit),
            enable_contact_gate=bool(args.enable_contact_gate),
            apply_compensation_only_during_contact=bool(
                args.apply_compensation_only_during_contact
            ),
        )
    )


def build_my_opt_env_config(args, params: MyOptParams) -> dict:
    rollout = baseline.load_rollout_demo()
    total_steps = rollout.compute_total_steps(rollout.RUN_DURATION_SEC, rollout.POLICY_PERIOD_SEC)
    env_config = copy.deepcopy(rollout.ENV_CONFIG)
    env_config["nominal_vise_pose_w"] = [
        float(value)
        for value in np.asarray(env_config["vise_pose_w"], dtype=np.float64).reshape(7)
    ]
    env_config["step_max"] = max(int(env_config.get("step_max", 0)), total_steps)
    env_config["history_len"] = baseline.get_policy_history_len(args)
    env_config["kin_obs_dim"] = 12
    env_config["force_obs_dim"] = 6
    env_config["action_dim"] = 12
    env_config["execution_error_compensation_gain_xyz"] = (
        _list6(args.tracking_compensation_gain, "tracking_compensation_gain")
        if bool(args.enable_free_space_tracking_compensation)
        else [0.0] * 6
    )
    env_config["execution_error_compensation_damping_gain_xyz"] = (
        _list6(
            args.tracking_compensation_damping_gain,
            "tracking_compensation_damping_gain",
        )
        if bool(args.enable_free_space_tracking_compensation)
        else [0.0] * 6
    )
    env_config["execution_error_compensation_integral_gain_xyz"] = (
        _list6(
            args.tracking_compensation_integral_gain,
            "tracking_compensation_integral_gain",
        )
        if bool(args.enable_free_space_tracking_compensation)
        else [0.0] * 6
    )
    env_config["execution_error_compensation_integral_limit_xyz"] = (
        _list6(
            args.tracking_compensation_integral_limit,
            "tracking_compensation_integral_limit",
        )
        if bool(args.enable_free_space_tracking_compensation)
        else [0.0] * 6
    )
    env_config["execution_error_compensation_integral_leak"] = max(
        float(args.tracking_compensation_integral_leak),
        0.0,
    )
    env_config["execution_error_compensation_reset_integral_during_contact"] = True
    env_config["execution_error_compensation_max_mps_xyz"] = _list6(args.tracking_compensation_max, "tracking_compensation_max")
    env_config["execution_error_compensation_mode"] = "controller_output"
    env_config["execution_error_compensation_clip_to_action_range"] = False
    env_config["execution_error_compensation_disable_during_contact"] = True
    env_config["servo_loop_trace_enabled"] = bool(args.enable_servo_loop_trace)
    env_config["servo_loop_trace_decimation"] = int(args.servo_loop_trace_decimation)
    env_config["servo_loop_trace_path"] = str(
        getattr(args, "servo_loop_trace_path", "")
    )
    env_config["servo_loop_trace_label"] = ""
    env_config["admittance_compensation_mode"] = "online_admittance_opt" if params.enabled else "none"
    env_config["online_admittance_optimization"] = {
        "enabled": bool(params.enabled),
        "apply_to_control": bool(params.enabled),
        "optimize_period_sec": float(params.optimize_period_sec),
        "horizon_sec": float(params.horizon_sec),
        "dt": float(params.dt),
        "maxiter": 1,
    }
    env_config["rbf_admittance_compensation"] = dict(env_config.get("rbf_admittance_compensation", {}))
    env_config["rbf_admittance_compensation"]["enabled"] = False
    env_config["rbf_admittance_compensation"]["apply_to_control"] = False
    env_config["rbf_config_paths"] = []
    env_config["rbf_cluster_config_path"] = ""
    return env_config


def install_my_optimizer(env, params: MyOptParams) -> ShortHorizonAdmittanceResidualController:
    controller = ShortHorizonAdmittanceResidualController(params)
    env.my_short_horizon_admittance_optimizer = controller
    env.online_admittance_opt_enabled = bool(params.enabled)
    env.online_admittance_opt_apply_to_control = bool(params.enabled)

    def my_compute_online_admittance_optimized_gains(self, *, target_kd, target_dd, compensated_target_velocity_cmd, wrench_world, tick):
        if not bool(params.enabled):
            debug = controller._empty_debug()
            debug.update(
                {
                    "online_adm_opt_enabled": False,
                    "online_adm_opt_status": "disabled",
                    "online_adm_opt_k_applied": np.asarray(target_kd, dtype=np.float64).reshape(6).copy(),
                    "online_adm_opt_d_applied": np.asarray(target_dd, dtype=np.float64).reshape(6).copy(),
                }
            )
            return np.asarray(target_kd, dtype=np.float64).reshape(6).copy(), np.asarray(target_dd, dtype=np.float64).reshape(6).copy(), debug
        e_current = np.asarray(self.eef_dn_controller.x_c - self.xd, dtype=np.float64).reshape(6)
        edot_current = np.asarray(self.eef_dn_controller.x_c_dot, dtype=np.float64).reshape(6) - np.asarray(compensated_target_velocity_cmd, dtype=np.float64).reshape(6)
        M_diag = np.diag(self.eef_dn_controller.Md).astype(np.float64, copy=False)
        K_app, D_app, debug = controller.step(
            K_RL=target_kd,
            D_RL=target_dd,
            M_diag=M_diag,
            e_current=e_current,
            edot_current=edot_current,
            wrench_world=wrench_world,
        )
        return K_app.copy(), D_app.copy(), debug

    env._compute_online_admittance_optimized_gains = types.MethodType(
        my_compute_online_admittance_optimized_gains,
        env,
    )
    return controller


def install_my_opt_csv_logger(rollout):
    base_logger = getattr(rollout, "_MY_OPT_ORIGINAL_CSV_LOGGER", rollout.RBFInputCsvLogger)
    if not hasattr(rollout, "_MY_OPT_ORIGINAL_CSV_LOGGER"):
        rollout._MY_OPT_ORIGINAL_CSV_LOGGER = base_logger

    def columns(prefix, size):
        return [f"{prefix}_{idx}" for idx in range(size)]

    class MyOptCsvLogger(base_logger):
        MY_VECTOR_SPECS = (
            ("online_adm_opt_delta_k", 6),
            ("online_adm_opt_delta_d", 6),
            ("online_adm_opt_k_applied", 6),
            ("online_adm_opt_d_applied", 6),
        )
        TRACKING_VECTOR_SPECS = (
            ("my_opt_x_d_w", 6),
            ("my_opt_x_c_w", 6),
            ("my_opt_x_actual_w", 6),
            ("my_opt_xc_minus_xd_w", 6),
            ("my_opt_x_actual_minus_xc_w", 6),
            ("my_opt_xdot_c_minus_xdot_d_w", 6),
            ("execution_velocity_compensation", 6),
            ("execution_error_compensation_integral", 6),
        )

        def _build_fieldnames(self):
            fieldnames = super()._build_fieldnames()
            fieldnames.extend(
                [
                    "online_adm_opt_enabled",
                    "online_adm_opt_apply_to_control",
                    "online_adm_opt_mode_active",
                    "my_opt_force_safety_gate_enabled",
                    "my_opt_delta_eta_step_limit_enabled",
                    "my_opt_contact_gate_enabled",
                    "my_opt_contact_only_compensation_enabled",
                    "my_opt_contact_ok_for_compensation",
                    "online_adm_opt_contact_active",
                    "online_adm_opt_alpha_c",
                    "my_opt_alpha_c_raw",
                    "online_adm_opt_force_norm",
                    "online_adm_opt_force_buffer_samples",
                    "online_adm_opt_success",
                    "online_adm_opt_status",
                    "online_adm_opt_objective",
                    "online_adm_opt_baseline_objective",
                    "online_adm_opt_iterations",
                    "online_adm_opt_nfev",
                    "my_opt_xc_xd_pos_err_norm",
                    "my_opt_xc_xd_rot_err_norm",
                    "my_opt_xc_xd_6d_err_norm",
                    "my_opt_x_actual_xc_pos_err_norm",
                    "my_opt_x_actual_xc_rot_err_norm",
                    "my_opt_x_actual_xc_6d_err_norm",
                    "my_opt_xdot_err_linear_norm",
                    "my_opt_xdot_err_angular_norm",
                    "my_opt_xdot_err_6d_norm",
                    "execution_velocity_compensation_linear_norm",
                    "execution_error_compensation_integral_linear_norm",
                ]
            )
            for prefix, size in self.MY_VECTOR_SPECS:
                fieldnames.extend(columns(prefix, size))
            for prefix, size in self.TRACKING_VECTOR_SPECS:
                fieldnames.extend(columns(prefix, size))
            return fieldnames

        def log_step(self, *, step_idx, step_info, done):
            x_d_w = np.asarray(
                step_info.get("desired_state_limited_w", np.zeros(6)),
                dtype=np.float64,
            ).reshape(6)
            x_c_w = np.asarray(
                step_info.get("controller_state_w", np.zeros(6)),
                dtype=np.float64,
            ).reshape(6)
            actual_pose_w = step_info.get("actual_pose_w", None)
            if actual_pose_w is None:
                x_actual_w = np.zeros(6, dtype=np.float64)
            else:
                x_actual_w = _pose_wxyz_to_state(
                    np.asarray(actual_pose_w, dtype=np.float64).reshape(7)
                )
            x_err_w = x_c_w - x_d_w
            actual_xc_err_w = x_actual_w - x_c_w
            xdot_err_w = np.asarray(
                step_info.get("controller_twist_error_w", np.zeros(6)),
                dtype=np.float64,
            ).reshape(6)
            row = {
                "run_id": self.run_id,
                "step_idx": int(step_idx),
                "done": int(bool(done)),
                "rbf_enabled": int(bool(step_info.get("rbf_enabled", False))),
                "rbf_apply_to_control": int(bool(step_info.get("rbf_apply_to_control", False))),
                "rbf_contact_active": int(bool(step_info.get("rbf_contact_active", False))),
                "rbf_contact_enter_condition_met": int(
                    bool(step_info.get("rbf_contact_enter_condition_met", False))
                ),
                "rbf_contact_exit_condition_met": int(
                    bool(step_info.get("rbf_contact_exit_condition_met", False))
                ),
                "rbf_contact_enter_counter": int(step_info.get("rbf_contact_enter_counter", 0)),
                "rbf_contact_exit_counter": int(step_info.get("rbf_contact_exit_counter", 0)),
                "rbf_contact_hold_timer_sec": float(step_info.get("rbf_contact_hold_timer_sec", 0.0)),
                "rbf_feature_mode": str(step_info.get("rbf_feature_mode", "")),
                "wrench_world_norm": float(step_info.get("wrench_world_norm", 0.0)),
                "velocity_error_norm": float(step_info.get("velocity_error_norm", 0.0)),
                "actual_twist_norm": float(step_info.get("actual_twist_norm", 0.0)),
                "online_adm_opt_enabled": int(bool(step_info.get("online_adm_opt_enabled", False))),
                "online_adm_opt_apply_to_control": int(bool(step_info.get("online_adm_opt_apply_to_control", False))),
                "online_adm_opt_mode_active": int(bool(step_info.get("online_adm_opt_mode_active", False))),
                "my_opt_force_safety_gate_enabled": int(
                    bool(step_info.get("my_opt_force_safety_gate_enabled", False))
                ),
                "my_opt_delta_eta_step_limit_enabled": int(
                    bool(step_info.get("my_opt_delta_eta_step_limit_enabled", False))
                ),
                "my_opt_contact_gate_enabled": int(
                    bool(step_info.get("my_opt_contact_gate_enabled", False))
                ),
                "my_opt_contact_only_compensation_enabled": int(
                    bool(step_info.get("my_opt_contact_only_compensation_enabled", False))
                ),
                "my_opt_contact_ok_for_compensation": int(
                    bool(step_info.get("my_opt_contact_ok_for_compensation", False))
                ),
                "online_adm_opt_contact_active": int(bool(step_info.get("online_adm_opt_contact_active", False))),
                "online_adm_opt_alpha_c": float(step_info.get("online_adm_opt_alpha_c", 0.0)),
                "my_opt_alpha_c_raw": float(step_info.get("my_opt_alpha_c_raw", 0.0)),
                "online_adm_opt_force_norm": float(step_info.get("online_adm_opt_force_norm", 0.0)),
                "online_adm_opt_force_buffer_samples": int(step_info.get("online_adm_opt_force_buffer_samples", 0)),
                "online_adm_opt_success": int(bool(step_info.get("online_adm_opt_success", False))),
                "online_adm_opt_status": str(step_info.get("online_adm_opt_status", "")),
                "online_adm_opt_objective": float(step_info.get("online_adm_opt_objective", float("nan"))),
                "online_adm_opt_baseline_objective": float(
                    step_info.get("online_adm_opt_baseline_objective", float("nan"))
                ),
                "online_adm_opt_iterations": int(step_info.get("online_adm_opt_iterations", 0)),
                "online_adm_opt_nfev": int(step_info.get("online_adm_opt_nfev", 0)),
                "my_opt_xc_xd_pos_err_norm": float(np.linalg.norm(x_err_w[:3])),
                "my_opt_xc_xd_rot_err_norm": float(np.linalg.norm(x_err_w[3:])),
                "my_opt_xc_xd_6d_err_norm": float(np.linalg.norm(x_err_w)),
                "my_opt_x_actual_xc_pos_err_norm": float(
                    np.linalg.norm(actual_xc_err_w[:3])
                ),
                "my_opt_x_actual_xc_rot_err_norm": float(
                    np.linalg.norm(actual_xc_err_w[3:])
                ),
                "my_opt_x_actual_xc_6d_err_norm": float(np.linalg.norm(actual_xc_err_w)),
                "my_opt_xdot_err_linear_norm": float(np.linalg.norm(xdot_err_w[:3])),
                "my_opt_xdot_err_angular_norm": float(np.linalg.norm(xdot_err_w[3:])),
                "my_opt_xdot_err_6d_norm": float(np.linalg.norm(xdot_err_w)),
                "execution_velocity_compensation_linear_norm": float(
                    np.linalg.norm(
                        np.asarray(
                            step_info.get(
                                "execution_velocity_compensation",
                                np.zeros(6),
                            ),
                            dtype=np.float64,
                        ).reshape(6)[:3]
                    )
                ),
                "execution_error_compensation_integral_linear_norm": float(
                    np.linalg.norm(
                        np.asarray(
                            step_info.get(
                                "execution_error_compensation_integral",
                                np.zeros(6),
                            ),
                            dtype=np.float64,
                        ).reshape(6)[:3]
                    )
                ),
            }
            for prefix, size in self.VECTOR_SPECS:
                if prefix == "rbf_contact_norms":
                    values = np.array(
                        [
                            step_info.get("rbf_force_norm_local", 0.0),
                            step_info.get("rbf_torque_norm_local", 0.0),
                            step_info.get("rbf_feature_norm", 0.0),
                        ],
                        dtype=np.float64,
                    )
                else:
                    values = np.asarray(step_info.get(prefix, np.zeros(size)), dtype=np.float64).reshape(-1)
                if values.size != size:
                    raise ValueError(f"`{prefix}` size mismatch: expected {size}, got {values.size}.")
                for column_name, value in zip(columns(prefix, size), values):
                    row[column_name] = float(value)
            for prefix, size in self.MY_VECTOR_SPECS:
                values = np.asarray(step_info.get(prefix, np.zeros(size)), dtype=np.float64).reshape(-1)
                if values.size != size:
                    raise ValueError(f"`{prefix}` size mismatch: expected {size}, got {values.size}.")
                for column_name, value in zip(columns(prefix, size), values):
                    row[column_name] = float(value)
            tracking_values = {
                "my_opt_x_d_w": x_d_w,
                "my_opt_x_c_w": x_c_w,
                "my_opt_x_actual_w": x_actual_w,
                "my_opt_xc_minus_xd_w": x_err_w,
                "my_opt_x_actual_minus_xc_w": actual_xc_err_w,
                "my_opt_xdot_c_minus_xdot_d_w": xdot_err_w,
                "execution_velocity_compensation": np.asarray(
                    step_info.get("execution_velocity_compensation", np.zeros(6)),
                    dtype=np.float64,
                ).reshape(6),
                "execution_error_compensation_integral": np.asarray(
                    step_info.get(
                        "execution_error_compensation_integral",
                        np.zeros(6),
                    ),
                    dtype=np.float64,
                ).reshape(6),
            }
            for prefix, size in self.TRACKING_VECTOR_SPECS:
                values = np.asarray(tracking_values[prefix], dtype=np.float64).reshape(-1)
                if values.size != size:
                    raise ValueError(f"`{prefix}` size mismatch: expected {size}, got {values.size}.")
                for column_name, value in zip(columns(prefix, size), values):
                    row[column_name] = float(value)
            self._writer.writerow(row)
            self._file.flush()
            return row

    rollout.RBFInputCsvLogger = MyOptCsvLogger


def compute_my_opt_summary(*, result_dir: Path, rollout_results: list[dict]) -> dict:
    peak = baseline.compute_peak_contact_force_summary(result_dir=result_dir, rollout_results=rollout_results)
    rows_by_run = baseline.read_rows_by_run(baseline.candidate_csv_paths(result_dir))
    rows = [
        row
        for result in rollout_results
        for run_id in result.get("new_run_ids", [])
        for row in rows_by_run.get(str(run_id), [])
    ]

    def parse_float(value):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return float("nan")
        return parsed if np.isfinite(parsed) else float("nan")

    def parse_bool(value) -> bool:
        return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}

    def vector_from_row(row: dict, prefix: str, size: int) -> np.ndarray:
        return np.asarray(
            [parse_float(row.get(f"{prefix}_{idx}")) for idx in range(size)],
            dtype=np.float64,
        )

    def tracking_error_norms(selected_rows: list[dict]) -> dict:
        pos_norms = []
        rot_norms = []
        full_norms = []
        actual_xc_pos_norms = []
        actual_xc_rot_norms = []
        actual_xc_full_norms = []
        linear_vel_norms = []
        angular_vel_norms = []
        full_vel_norms = []
        for row in selected_rows:
            if "my_opt_xc_minus_xd_w_0" in row:
                x_err = vector_from_row(row, "my_opt_xc_minus_xd_w", 6)
            else:
                x_err = vector_from_row(row, "controller_state_error_w", 6)
            if "my_opt_xdot_c_minus_xdot_d_w_0" in row:
                xdot_err = vector_from_row(row, "my_opt_xdot_c_minus_xdot_d_w", 6)
            else:
                xdot_err = vector_from_row(row, "controller_twist_error_w", 6)
            if "my_opt_x_actual_minus_xc_w_0" in row:
                actual_xc_err = vector_from_row(row, "my_opt_x_actual_minus_xc_w", 6)
            else:
                actual_xc_err = np.full(6, np.nan, dtype=np.float64)
            if np.all(np.isfinite(x_err)):
                pos_norms.append(float(np.linalg.norm(x_err[:3])))
                rot_norms.append(float(np.linalg.norm(x_err[3:])))
                full_norms.append(float(np.linalg.norm(x_err)))
            if np.all(np.isfinite(actual_xc_err)):
                actual_xc_pos_norms.append(float(np.linalg.norm(actual_xc_err[:3])))
                actual_xc_rot_norms.append(float(np.linalg.norm(actual_xc_err[3:])))
                actual_xc_full_norms.append(float(np.linalg.norm(actual_xc_err)))
            if np.all(np.isfinite(xdot_err)):
                linear_vel_norms.append(float(np.linalg.norm(xdot_err[:3])))
                angular_vel_norms.append(float(np.linalg.norm(xdot_err[3:])))
                full_vel_norms.append(float(np.linalg.norm(xdot_err)))
        return {
            "num_rows": int(len(selected_rows)),
            "position_error_norm": _summary(pos_norms),
            "rotation_error_norm": _summary(rot_norms),
            "state_6d_error_norm": _summary(full_norms),
            "actual_minus_controller_position_error_norm": _summary(actual_xc_pos_norms),
            "actual_minus_controller_rotation_error_norm": _summary(actual_xc_rot_norms),
            "actual_minus_controller_6d_error_norm": _summary(actual_xc_full_norms),
            "linear_velocity_error_norm": _summary(linear_vel_norms),
            "angular_velocity_error_norm": _summary(angular_vel_norms),
            "twist_6d_error_norm": _summary(full_vel_norms),
        }

    contact_rows = [row for row in rows if parse_bool(row.get("online_adm_opt_contact_active", 0))]
    free_space_rows = [
        row for row in rows if not parse_bool(row.get("online_adm_opt_contact_active", 0))
    ]
    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("online_adm_opt_status", "")).strip() or "missing"
        status_counts[status] = status_counts.get(status, 0) + 1
    return {
        "peak_contact_force_summary": peak,
        "num_rows": int(len(rows)),
        "num_opt_success_rows": int(
            sum(str(row.get("online_adm_opt_success", "0")).strip() in {"1", "true", "True"} for row in rows)
        ),
        "status_counts": dict(sorted(status_counts.items())),
        "alpha_c": _summary([parse_float(row.get("online_adm_opt_alpha_c")) for row in rows]),
        "objective": _summary([parse_float(row.get("online_adm_opt_objective")) for row in rows]),
        "force_norm": _summary([parse_float(row.get("online_adm_opt_force_norm")) for row in rows]),
        "tracking_error": {
            "definition": "x error is controller_state_w - desired_state_limited_w, i.e. x_c - x_d.",
            "all": tracking_error_norms(rows),
            "free_space": tracking_error_norms(free_space_rows),
            "contact": tracking_error_norms(contact_rows),
        },
    }


def append_summary_row(path: Path, row: dict):
    fieldnames = [
        "run_id",
        "started_at",
        "num_evals",
        "success_rate",
        "execution_time_mean_sec",
        "execution_time_max_sec",
        "execution_time_min_sec",
        "execution_time_std_sec",
        "peak_contact_force_mean",
        "peak_contact_force_max",
        "peak_contact_force_min",
        "peak_contact_force_std",
        "failure_reasons",
        "details_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size <= 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fieldnames})


def plot_actual_minus_xc_translation_for_eval(
    *,
    result_dir: Path,
    run_dir: Path,
    eval_idx: int,
    result: dict,
) -> list[str]:
    run_ids = [str(run_id) for run_id in result.get("new_run_ids", [])]
    if not run_ids:
        return []
    rows_by_run = baseline.read_rows_by_run(baseline.candidate_csv_paths(result_dir))
    plot_dir = run_dir / "actual_xc_translation_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def parse_float(value, default=float("nan")):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        return parsed if np.isfinite(parsed) else default

    for run_id in run_ids:
        rows = rows_by_run.get(run_id, [])
        if not rows:
            continue
        rows = sorted(rows, key=lambda row: parse_float(row.get("step_idx"), 0.0))
        step = np.asarray(
            [parse_float(row.get("step_idx"), idx) for idx, row in enumerate(rows)],
            dtype=np.float64,
        )
        err = np.asarray(
            [
                [
                    parse_float(row.get(f"my_opt_x_actual_minus_xc_w_{axis}"))
                    for axis in range(3)
                ]
                for row in rows
            ],
            dtype=np.float64,
        )
        valid = np.all(np.isfinite(err), axis=1) & np.isfinite(step)
        if not np.any(valid):
            continue
        step = step[valid]
        err_mm = err[valid] * 1000.0
        contact = np.asarray(
            [
                str(row.get("online_adm_opt_contact_active", "0")).strip().lower()
                in {"1", "true", "yes", "y", "on"}
                for row, ok in zip(rows, valid)
                if ok
            ],
            dtype=bool,
        )

        fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=140)
        for axis, label in enumerate(("x", "y", "z")):
            ax.plot(step, err_mm[:, axis], linewidth=1.4, label=f"{label} actual - xc")
        if contact.size == step.size and np.any(contact):
            ax.fill_between(
                step,
                np.nanmin(err_mm) - 0.5,
                np.nanmax(err_mm) + 0.5,
                where=contact,
                color="tab:red",
                alpha=0.08,
                label="contact",
                step="mid",
            )
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_title(f"eval {eval_idx} | {run_id} | x_actual - x_c translation")
        ax.set_xlabel("step")
        ax.set_ylabel("translation error [mm]")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        safe_run_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in run_id)
        out_path = plot_dir / f"eval_{int(eval_idx):03d}_{safe_run_id}_actual_minus_xc_xyz.png"
        fig.savefig(out_path)
        plt.close(fig)
        saved_paths.append(str(out_path))
    return saved_paths


def plot_force_xyz_for_eval(
    *,
    result_dir: Path,
    run_dir: Path,
    eval_idx: int,
    result: dict,
) -> list[str]:
    run_ids = [str(run_id) for run_id in result.get("new_run_ids", [])]
    if not run_ids:
        return []
    rows_by_run = baseline.read_rows_by_run(baseline.candidate_csv_paths(result_dir))
    plot_dir = run_dir / "force_xyz_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def parse_float(value, default=float("nan")):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        return parsed if np.isfinite(parsed) else default

    for run_id in run_ids:
        rows = rows_by_run.get(run_id, [])
        if not rows:
            continue
        rows = sorted(rows, key=lambda row: parse_float(row.get("step_idx"), 0.0))
        step = np.asarray(
            [parse_float(row.get("step_idx"), idx) for idx, row in enumerate(rows)],
            dtype=np.float64,
        )
        force = np.asarray(
            [
                [parse_float(row.get(f"wrench_world_{axis}")) for axis in range(3)]
                for row in rows
            ],
            dtype=np.float64,
        )
        valid = np.all(np.isfinite(force), axis=1) & np.isfinite(step)
        if not np.any(valid):
            continue
        step = step[valid]
        force = force[valid]
        contact = np.asarray(
            [
                str(row.get("online_adm_opt_contact_active", "0")).strip().lower()
                in {"1", "true", "yes", "y", "on"}
                for row, ok in zip(rows, valid)
                if ok
            ],
            dtype=bool,
        )

        fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=140)
        for axis, label in enumerate(("Fx", "Fy", "Fz")):
            ax.plot(step, force[:, axis], linewidth=1.4, label=label)
        if contact.size == step.size and np.any(contact):
            y_min = float(np.nanmin(force))
            y_max = float(np.nanmax(force))
            pad = max(0.5, 0.05 * max(abs(y_min), abs(y_max), 1.0))
            ax.fill_between(
                step,
                y_min - pad,
                y_max + pad,
                where=contact,
                color="tab:red",
                alpha=0.08,
                label="contact",
                step="mid",
            )
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_title(f"eval {eval_idx} | {run_id} | world-frame contact force")
        ax.set_xlabel("step")
        ax.set_ylabel("force [N]")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        safe_run_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in run_id)
        out_path = plot_dir / f"eval_{int(eval_idx):03d}_{safe_run_id}_force_xyz.png"
        fig.savefig(out_path)
        plt.close(fig)
        saved_paths.append(str(out_path))
    return saved_paths


def plot_force_norm_for_eval(
    *,
    result_dir: Path,
    run_dir: Path,
    eval_idx: int,
    result: dict,
) -> list[str]:
    run_ids = [str(run_id) for run_id in result.get("new_run_ids", [])]
    if not run_ids:
        return []
    rows_by_run = baseline.read_rows_by_run(baseline.candidate_csv_paths(result_dir))
    plot_dir = run_dir / "force_xyz_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def parse_float(value, default=float("nan")):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        return parsed if np.isfinite(parsed) else default

    for run_id in run_ids:
        rows = rows_by_run.get(run_id, [])
        if not rows:
            continue
        rows = sorted(rows, key=lambda row: parse_float(row.get("step_idx"), 0.0))
        step = np.asarray(
            [parse_float(row.get("step_idx"), idx) for idx, row in enumerate(rows)],
            dtype=np.float64,
        )
        force_norm = np.asarray(
            [
                parse_float(
                    row.get("wrench_world_norm"),
                    default=float("nan"),
                )
                for row in rows
            ],
            dtype=np.float64,
        )
        if not np.any(np.isfinite(force_norm)):
            force_xyz = np.asarray(
                [
                    [parse_float(row.get(f"wrench_world_{axis}")) for axis in range(3)]
                    for row in rows
                ],
                dtype=np.float64,
            )
            force_norm = np.linalg.norm(force_xyz, axis=1)
        valid = np.isfinite(force_norm) & np.isfinite(step)
        if not np.any(valid):
            continue
        step = step[valid]
        force_norm = force_norm[valid]
        contact = np.asarray(
            [
                str(row.get("online_adm_opt_contact_active", "0")).strip().lower()
                in {"1", "true", "yes", "y", "on"}
                for row, ok in zip(rows, valid)
                if ok
            ],
            dtype=bool,
        )

        fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=140)
        ax.plot(step, force_norm, linewidth=1.5, color="tab:blue", label="||F||")
        if contact.size == step.size and np.any(contact):
            y_min = 0.0
            y_max = float(np.nanmax(force_norm))
            pad = max(0.5, 0.05 * max(y_max, 1.0))
            ax.fill_between(
                step,
                y_min,
                y_max + pad,
                where=contact,
                color="tab:red",
                alpha=0.08,
                label="contact",
                step="mid",
            )
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_title(f"eval {eval_idx} | {run_id} | world-frame force norm")
        ax.set_xlabel("step")
        ax.set_ylabel("force norm [N]")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        safe_run_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in run_id)
        out_path = plot_dir / f"eval_{int(eval_idx):03d}_{safe_run_id}_force_norm.png"
        fig.savefig(out_path)
        plt.close(fig)
        saved_paths.append(str(out_path))
    return saved_paths


def make_nominal_final_reset_pose(*, nominal_vise_pose_w, rng) -> dict:
    reset_pose = sample_pre_rl_random_pose(rng)
    vise_pose_w = np.asarray(nominal_vise_pose_w, dtype=np.float64).reshape(7)
    reset_pose["vise_pose_w"] = [float(value) for value in vise_pose_w]
    reset_pose["vise_xy_offset"] = [0.0, 0.0]
    reset_pose["vise_xy_random_radius_min"] = 0.0
    reset_pose["vise_xy_random_radius"] = 0.0
    reset_pose["final_reset_target"] = "random_pre_rl_pose_with_nominal_vise"
    return reset_pose


def main():
    args = make_runner_compatible_args(parse_args())
    resolve_paths(args)
    params = make_my_opt_params(args)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    args.auto_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("my_opt_%Y%m%d_%H%M%S")
    run_dir = args.auto_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    args.servo_loop_trace_path = run_dir / "servo_loop_trace.csv"

    env = None
    policy = None
    rollout = baseline.load_rollout_demo()
    install_my_opt_csv_logger(rollout)
    nominal_vise_pose_w = np.asarray(rollout.ENV_CONFIG["vise_pose_w"], dtype=np.float64).reshape(7)
    placeholder_weights = np.zeros((1, 1), dtype=np.float64)

    baseline.atomic_write_json(
        run_dir / "my_opt_config.json",
        {
            "run_id": run_id,
            "started_at": baseline.now_string(),
            "num_evals": int(args.num_evals),
            "random_seed": int(args.random_seed),
            "actor_path": str(args.actor_path),
            "policy_arch": args.policy_arch,
            "policy_network": baseline.get_policy_network_name(args),
            "policy_history_len": baseline.get_policy_history_len(args),
            "rollout_csv_path": str(
                baseline.resolve_candidate_csv_path(
                    args.result_dir,
                    apply_to_control=args.enable_rbf_correction,
                    csv_stem=args.rollout_csv_stem,
                )
            ),
            "nominal_vise_pose_w": [
                float(value)
                for value in np.asarray(
                    baseline.load_rollout_demo().ENV_CONFIG["vise_pose_w"],
                    dtype=np.float64,
                ).reshape(7)
            ],
            "enable_my_opt": bool(params.enabled),
            "enable_free_space_tracking_compensation": bool(
                args.enable_free_space_tracking_compensation
            ),
            "tracking_compensation_gain": _list6(
                args.tracking_compensation_gain,
                "tracking_compensation_gain",
            ),
            "tracking_compensation_damping_gain": _list6(
                args.tracking_compensation_damping_gain,
                "tracking_compensation_damping_gain",
            ),
            "tracking_compensation_integral_gain": _list6(
                args.tracking_compensation_integral_gain,
                "tracking_compensation_integral_gain",
            ),
            "tracking_compensation_integral_limit": _list6(
                args.tracking_compensation_integral_limit,
                "tracking_compensation_integral_limit",
            ),
            "tracking_compensation_integral_leak": float(
                args.tracking_compensation_integral_leak
            ),
            "tracking_compensation_max": _list6(
                args.tracking_compensation_max,
                "tracking_compensation_max",
            ),
            "tracking_compensation_mode": "controller_output",
            "enable_actual_xc_translation_plot": bool(
                args.enable_actual_xc_translation_plot
            ),
            "enable_force_xyz_plot": bool(args.enable_force_xyz_plot),
            "enable_servo_loop_trace": bool(args.enable_servo_loop_trace),
            "servo_loop_trace_decimation": int(args.servo_loop_trace_decimation),
            "servo_loop_trace_path": str(args.servo_loop_trace_path),
            "enable_final_nominal_reset": bool(args.enable_final_nominal_reset),
            "my_opt": {
                "horizon_sec": float(params.horizon_sec),
                "dt": float(params.dt),
                "horizon_steps": int(params.horizon_steps),
                "optimize_period_sec": float(params.optimize_period_sec),
                "optimize_interval_steps": int(params.optimize_interval_steps),
                "contact_on_threshold": float(params.contact_on_threshold),
                "contact_off_threshold": float(params.contact_off_threshold),
                "contact_on_steps": int(params.contact_on_steps),
                "contact_off_steps": int(params.contact_off_steps),
                "alpha_on_rate": float(params.alpha_on_rate),
                "alpha_off_rate": float(params.alpha_off_rate),
                "w_e": float(params.w_e),
                "w_v": float(params.w_v),
                "w_a": float(params.w_a),
                "w_t": float(params.w_t),
                "delta_regularization": float(params.delta_regularization),
                "delta_rate_regularization": float(params.delta_rate_regularization),
                "time_weight_mode": params.time_weight_mode,
                "Q_e": params.q_e.tolist(),
                "Q_v": params.q_v.tolist(),
                "Q_a": params.q_a.tolist(),
                "F_safe": params.f_safe.tolist(),
                "enable_force_clip": bool(params.enable_force_clip),
                "force_clip": (
                    params.force_clip.tolist()
                    if params.force_clip is not None
                    else None
                ),
                "delta_K_min": params.delta_K_min.tolist(),
                "delta_K_max": params.delta_K_max.tolist(),
                "delta_D_min": params.delta_D_min.tolist(),
                "delta_D_max": params.delta_D_max.tolist(),
                "delta_eta_step_max": params.delta_eta_step_max.tolist(),
                "K_min": params.K_min.tolist(),
                "K_max": params.K_max.tolist(),
                "D_min": params.D_min.tolist(),
                "D_max": params.D_max.tolist(),
                "opt_method": params.opt_method,
                "opt_maxiter": int(params.opt_maxiter),
                "enable_force_safety_gate": bool(params.enable_force_safety_gate),
                "enable_delta_eta_step_limit": bool(params.enable_delta_eta_step_limit),
                "enable_contact_gate": bool(params.enable_contact_gate),
                "apply_compensation_only_during_contact": bool(
                    params.apply_compensation_only_during_contact
                ),
            },
            "vise_pose_xy_randomization": {
                "radius_min": float(args.vise_pose_xy_random_radius_min),
                "radius_max": float(args.vise_pose_xy_random_radius),
                "sampling": "uniform_annulus_area",
            },
        },
    )

    try:
        if not args.dry_run:
            env_config = build_my_opt_env_config(args, params)
            nominal_vise_pose_w = np.asarray(env_config["vise_pose_w"], dtype=np.float64).reshape(7)
            env = rollout.RLEnv_Rbf_Comp(rollout.get_data_path, config=env_config)
            my_controller = install_my_optimizer(env, params)
            policy = baseline.build_baseline_policy_from_env(env, args.actor_path, args, rollout)
            placeholder_weights = np.asarray(env.rbf_admittance_compensator.weights, dtype=np.float64)
        else:
            my_controller = ShortHorizonAdmittanceResidualController(params)

        print("my-opt auto-run mode: RL policy + short-horizon record/replay admittance residual optimizer", flush=True)
        print(f"run_dir={run_dir}", flush=True)
        print(f"actor_path={args.actor_path}", flush=True)
        print(f"policy_arch={args.policy_arch}", flush=True)
        print(f"policy_network={baseline.get_policy_network_name(args)}", flush=True)
        print(f"policy_history_len={baseline.get_policy_history_len(args)}", flush=True)
        print(f"num_evals={args.num_evals}", flush=True)
        print(f"enable_my_opt={bool(params.enabled)}", flush=True)
        print(
            f"horizon_sec={params.horizon_sec} | dt={params.dt} | "
            f"H={params.horizon_steps} | optimize_period_sec={params.optimize_period_sec}",
            flush=True,
        )
        print(
            "contact_gate="
            f"{bool(params.enable_contact_gate)} | "
            f"on>{params.contact_on_threshold}x{params.contact_on_steps}, "
            f"off<{params.contact_off_threshold}x{params.contact_off_steps}, "
            f"alpha+={params.alpha_on_rate}, alpha-={params.alpha_off_rate}",
            flush=True,
        )
        print(
            "my_opt_switches="
            f"force_safety_gate={bool(params.enable_force_safety_gate)} | "
            f"delta_eta_step_limit={bool(params.enable_delta_eta_step_limit)} | "
            "apply_compensation_only_during_contact="
            f"{bool(params.apply_compensation_only_during_contact)}",
            flush=True,
        )
        print(
            "force_clip="
            f"{params.force_clip.tolist() if params.force_clip is not None else 'disabled'}",
            flush=True,
        )
        print(
            "vise_pose_xy_random_radius="
            f"[{float(args.vise_pose_xy_random_radius_min):.6f}, "
            f"{float(args.vise_pose_xy_random_radius):.6f}]",
            flush=True,
        )
        print(
            "servo_loop_trace="
            f"{bool(args.enable_servo_loop_trace)} | "
            f"decimation={int(args.servo_loop_trace_decimation)} | "
            f"path={args.servo_loop_trace_path}",
            flush=True,
        )

        rollout_results = []
        final_nominal_reset_result = None
        rng = np.random.default_rng(int(args.random_seed))
        for eval_idx in range(1, int(args.num_evals) + 1):
            my_controller.reset()
            reset_pose = sample_pre_rl_random_pose(rng)
            vise_pose_w, vise_xy_offset = baseline.sample_vise_pose_w_for_eval(
                nominal_vise_pose_w=nominal_vise_pose_w,
                xy_radius=float(args.vise_pose_xy_random_radius),
                xy_radius_min=float(args.vise_pose_xy_random_radius_min),
                rng=rng,
            )
            vise_pose_list = baseline.apply_vise_pose_w_for_eval(
                env=env,
                rollout=rollout,
                vise_pose_w=vise_pose_w,
            )
            reset_pose["vise_pose_w"] = vise_pose_list
            reset_pose["vise_xy_offset"] = vise_xy_offset
            reset_pose["vise_xy_random_radius_min"] = float(args.vise_pose_xy_random_radius_min)
            reset_pose["vise_xy_random_radius"] = float(args.vise_pose_xy_random_radius)
            print(
                f"[my-opt eval {eval_idx}/{int(args.num_evals)}] start reset + rollout | "
                f"vise_xy=({vise_pose_list[0]:.6f}, {vise_pose_list[1]:.6f}) | "
                f"offset=({vise_xy_offset[0]:+.6f}, {vise_xy_offset[1]:+.6f})",
                flush=True,
            )
            if args.dry_run:
                result = {
                    "label": run_id,
                    "eval_idx": int(eval_idx),
                    "success": True,
                    "new_run_ids": [],
                    "sample_result": {"step_count": 0},
                }
                rollout_results.append(result)
                print(
                    f"[my-opt eval {eval_idx}/{int(args.num_evals)}] dry-run done",
                    flush=True,
                )
                continue
            try:
                if hasattr(env, "servo_loop_trace_label"):
                    env.servo_loop_trace_label = f"eval_{int(eval_idx):03d}"
                result = baseline.evaluate_candidate_in_process(
                    args=args,
                    env=env,
                    policy=policy,
                    candidate_dir=args.result_dir,
                    label=run_id,
                    eval_idx=eval_idx,
                    reset_pose=reset_pose,
                    weights=placeholder_weights,
                )
            except Exception as exc:  # noqa: BLE001
                if not args.keep_going_on_rollout_failure:
                    raise
                result = {
                    "label": run_id,
                    "eval_idx": int(eval_idx),
                    "success": False,
                    "new_run_ids": [],
                    "error": repr(exc),
                }
                print(f"[my-opt eval {eval_idx}] failed: {result['error']}", flush=True)
            baseline.strip_rollout_objective_fields(result)
            rollout_results.append(result)
            if bool(args.enable_actual_xc_translation_plot):
                try:
                    plot_paths = plot_actual_minus_xc_translation_for_eval(
                        result_dir=args.result_dir,
                        run_dir=run_dir,
                        eval_idx=eval_idx,
                        result=result,
                    )
                    result["actual_xc_translation_plot_paths"] = plot_paths
                    if plot_paths:
                        print(
                            f"[my-opt eval {eval_idx}/{int(args.num_evals)}] "
                            f"saved x_actual-x_c plots: {len(plot_paths)}",
                            flush=True,
                        )
                except Exception as plot_exc:  # noqa: BLE001
                    result["actual_xc_translation_plot_error"] = repr(plot_exc)
                    print(
                        f"[my-opt eval {eval_idx}/{int(args.num_evals)}] "
                        f"plot failed: {repr(plot_exc)}",
                        flush=True,
                    )
            if bool(args.enable_force_xyz_plot):
                try:
                    force_plot_paths = plot_force_xyz_for_eval(
                        result_dir=args.result_dir,
                        run_dir=run_dir,
                        eval_idx=eval_idx,
                        result=result,
                    )
                    force_norm_plot_paths = plot_force_norm_for_eval(
                        result_dir=args.result_dir,
                        run_dir=run_dir,
                        eval_idx=eval_idx,
                        result=result,
                    )
                    result["force_xyz_plot_paths"] = force_plot_paths
                    result["force_norm_plot_paths"] = force_norm_plot_paths
                    if force_plot_paths:
                        print(
                            f"[my-opt eval {eval_idx}/{int(args.num_evals)}] "
                            f"saved force xyz plots: {len(force_plot_paths)} | "
                            f"force norm plots: {len(force_norm_plot_paths)}",
                            flush=True,
                        )
                except Exception as plot_exc:  # noqa: BLE001
                    result["force_xyz_plot_error"] = repr(plot_exc)
                    print(
                        f"[my-opt eval {eval_idx}/{int(args.num_evals)}] "
                        f"force plot failed: {repr(plot_exc)}",
                        flush=True,
                    )
            sample_result = result.get("sample_result") or {}
            print(
                f"[my-opt eval {eval_idx}/{int(args.num_evals)}] done | "
                f"success={int(bool(result.get('success', False)))} | "
                f"steps={sample_result.get('step_count', 'NA')} | "
                f"reason={baseline.describe_sample_stop_reason(result)}",
                flush=True,
            )

        if bool(args.enable_final_nominal_reset) and not args.dry_run and env is not None:
            nominal_vise_pose_list = baseline.apply_vise_pose_w_for_eval(
                env=env,
                rollout=rollout,
                vise_pose_w=nominal_vise_pose_w,
            )
            final_reset_pose = make_nominal_final_reset_pose(
                nominal_vise_pose_w=nominal_vise_pose_list,
                rng=rng,
            )
            print(
                "[my-opt final reset] start random initial reset with nominal vise | "
                f"vise_xy=({nominal_vise_pose_list[0]:.6f}, "
                f"{nominal_vise_pose_list[1]:.6f}) | offset=(+0.000000, +0.000000)",
                flush=True,
            )
            try:
                my_controller.reset()
                if hasattr(env, "servo_loop_trace_label"):
                    env.servo_loop_trace_label = "final_reset"
                baseline.run_pre_rl_reset_once(env, reset_pose=final_reset_pose)
                final_nominal_reset_result = {
                    "enabled": True,
                    "success": True,
                    "reset_pose": final_reset_pose,
                }
                print("[my-opt final reset] done | success=1", flush=True)
            except Exception as reset_exc:  # noqa: BLE001
                final_nominal_reset_result = {
                    "enabled": True,
                    "success": False,
                    "reset_pose": final_reset_pose,
                    "error": repr(reset_exc),
                    "traceback": traceback.format_exc(),
                }
                print(
                    f"[my-opt final reset] failed: {repr(reset_exc)}",
                    flush=True,
                )
        else:
            final_nominal_reset_result = {
                "enabled": bool(args.enable_final_nominal_reset),
                "success": None,
                "skipped": True,
                "reason": "dry_run_or_no_env" if bool(args.enable_final_nominal_reset) else "disabled",
            }

        success_values = [float(bool(item.get("success", False))) for item in rollout_results]
        success_rate = 0.0 if not success_values else float(np.mean(success_values))
        failure_reasons = baseline.summarize_failure_reasons(rollout_results)
        my_opt_summary = compute_my_opt_summary(
            result_dir=args.result_dir,
            rollout_results=rollout_results,
        )
        peak_contact_force_summary = my_opt_summary["peak_contact_force_summary"]
        force_summary = peak_contact_force_summary["force_norm_world"]
        per_eval_metrics = baseline.attach_eval_metrics_to_rollouts(
            rollout_results=rollout_results,
            peak_contact_force_summary=peak_contact_force_summary,
        )
        execution_time_summary = baseline.compute_execution_time_summary(rollout_results)
        tracking_error_summary = my_opt_summary["tracking_error"]
        eval_metrics_path = run_dir / "eval_metrics.csv"
        baseline.write_eval_metrics_csv(eval_metrics_path, per_eval_metrics)
        details_path = run_dir / "my_opt_results.json"
        baseline.atomic_write_json(
            details_path,
            {
                "run_id": run_id,
                "success_rate": success_rate,
                "failure_reasons": failure_reasons,
                "my_opt_summary": my_opt_summary,
                "tracking_error_summary": tracking_error_summary,
                "execution_time_summary": execution_time_summary,
                "peak_contact_force_summary": peak_contact_force_summary,
                "eval_metrics_csv": str(eval_metrics_path),
                "final_nominal_reset": final_nominal_reset_result,
                "rollouts": rollout_results,
            },
        )
        append_summary_row(
            args.summary_log_path,
            {
                "run_id": run_id,
                "started_at": baseline.now_string(),
                "num_evals": int(args.num_evals),
                "success_rate": f"{success_rate:.3f}",
                "execution_time_mean_sec": baseline.format_objective(execution_time_summary["mean"]),
                "execution_time_max_sec": baseline.format_objective(execution_time_summary["max"]),
                "execution_time_min_sec": baseline.format_objective(execution_time_summary["min"]),
                "execution_time_std_sec": baseline.format_objective(execution_time_summary["std"]),
                "peak_contact_force_mean": baseline.format_objective(force_summary["mean"]),
                "peak_contact_force_max": baseline.format_objective(force_summary["max"]),
                "peak_contact_force_min": baseline.format_objective(force_summary["min"]),
                "peak_contact_force_std": baseline.format_objective(force_summary["std"]),
                "failure_reasons": failure_reasons,
                "details_path": str(details_path),
            },
        )
        baseline.atomic_write_json(
            args.state_path,
            {
                "updated_at": baseline.now_string(),
                "status": "stopped",
                "run_id": run_id,
                "success_rate": success_rate,
                "failure_reasons": failure_reasons,
                "my_opt_summary": my_opt_summary,
                "execution_time_summary": execution_time_summary,
                "peak_contact_force_summary": peak_contact_force_summary,
                "eval_metrics_csv": str(eval_metrics_path),
                "final_nominal_reset": final_nominal_reset_result,
                "details_path": str(details_path),
            },
        )
        print(
            f"my-opt done | success_rate={success_rate:.3f} | "
            f"failures={failure_reasons or 'none'}",
            flush=True,
        )
        print(
            "peak_contact_force_norm_world | "
            f"mean={baseline.format_objective(force_summary['mean'])} | "
            f"max={baseline.format_objective(force_summary['max'])} | "
            f"min={baseline.format_objective(force_summary['min'])} | "
            f"std={baseline.format_objective(force_summary['std'])} | "
            f"count={int(force_summary['count'])}",
            flush=True,
        )
        print(
            "execution_time_sec | "
            f"mean={baseline.format_objective(execution_time_summary['mean'])} | "
            f"max={baseline.format_objective(execution_time_summary['max'])} | "
            f"min={baseline.format_objective(execution_time_summary['min'])} | "
            f"std={baseline.format_objective(execution_time_summary['std'])} | "
            f"count={int(execution_time_summary['count'])}",
            flush=True,
        )
        free_pos = tracking_error_summary["free_space"]["position_error_norm"]
        contact_pos = tracking_error_summary["contact"]["position_error_norm"]
        free_actual_xc = tracking_error_summary["free_space"][
            "actual_minus_controller_position_error_norm"
        ]
        contact_actual_xc = tracking_error_summary["contact"][
            "actual_minus_controller_position_error_norm"
        ]
        print(
            "tracking x_c_minus_x_d position_norm | "
            f"free_mean={baseline.format_objective(free_pos['mean'])} | "
            f"free_max={baseline.format_objective(free_pos['max'])} | "
            f"contact_mean={baseline.format_objective(contact_pos['mean'])} | "
            f"contact_max={baseline.format_objective(contact_pos['max'])}",
            flush=True,
        )
        print(
            "tracking x_actual_minus_x_c position_norm | "
            f"free_mean={baseline.format_objective(free_actual_xc['mean'])} | "
            f"free_max={baseline.format_objective(free_actual_xc['max'])} | "
            f"contact_mean={baseline.format_objective(contact_actual_xc['mean'])} | "
            f"contact_max={baseline.format_objective(contact_actual_xc['max'])}",
            flush=True,
        )
        print(f"details={details_path}", flush=True)
        print(f"eval_metrics_csv={eval_metrics_path}", flush=True)
        print(f"summary_csv={args.summary_log_path}", flush=True)
        if bool(args.enable_servo_loop_trace):
            print(f"servo_loop_trace={args.servo_loop_trace_path}", flush=True)
    except Exception as exc:  # noqa: BLE001
        error_path = run_dir / "my_opt_error.json"
        baseline.atomic_write_json(
            error_path,
            {
                "updated_at": baseline.now_string(),
                "status": "error",
                "run_id": run_id,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        print(f"my-opt fatal error: {repr(exc)}", flush=True)
        print(f"error_details={error_path}", flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
