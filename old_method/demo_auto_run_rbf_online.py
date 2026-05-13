import argparse
import copy
import csv
import json
import time
import traceback
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rclpy

import demo_auto_run_baseline_paper as baseline
import old_method.demo_auto_run_rbf_onpolicy_paper as paper
from developsuit.DRL_utils import MLPActorDeployer, TCNActorDeployer
from developsuit.env.rl_env_rbf_comp2 import (
    _rotate_spatial_to_local,
    quat2mat_wxyz,
)


PROJECT_ROOT = paper.PROJECT_ROOT

DEFAULT_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_online_1"
DEFAULT_AUTO_DIR = DEFAULT_RESULT_DIR / "auto_run_rbf_online"
# DEFAULT_BASELINE_ACTOR_PATH = PROJECT_ROOT / "result" / "mlp_single_frame_2/actor_best.pth"
# DEFAULT_POLICY_ARCH = "mlp"
DEFAULT_BASELINE_ACTOR_PATH = PROJECT_ROOT / "result" / "142/actor_best.pth"
DEFAULT_POLICY_ARCH = "tcn"
DEFAULT_MLP_HISTORY_LEN = 1
DEFAULT_TCN_HISTORY_LEN = 8
DEFAULT_MLP_HIDDEN_DIM = 256
DEFAULT_NUM_EVALS = 10
DEFAULT_RANDOM_SEED = 7
DEFAULT_ENABLE_RBF_ONLINE_UPDATE = True
DEFAULT_ENABLE_RBF_CORRECTION = True
DEFAULT_RBF_FORCE_ONLY_INPUT = True
DEFAULT_ENABLE_ONLINE_ADMITTANCE_OPTIMIZATION = False
DEFAULT_ENABLE_FREE_SPACE_TRACKING_COMPENSATION = False
DEFAULT_TRACKING_COMPENSATION_GAIN = [0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
DEFAULT_TRACKING_COMPENSATION_MAX = [0.01, 0.01, 0.005, 0.1, 0.1, 0.1]
DEFAULT_VISE_POSE_XY_RANDOM_RADIUS_MIN = 0.0
DEFAULT_VISE_POSE_XY_RANDOM_RADIUS = 0.003
DEFAULT_ONLINE_LAMBDA_E = [5.0, 5.0, 5.0, 2.0, 2.0, 2.0]
DEFAULT_ONLINE_F_SAFE_BAR = [0.2] * 6
DEFAULT_ONLINE_S_DEAD = 0.02
DEFAULT_ONLINE_F_DEAD = 0.02
DEFAULT_ONLINE_ETA0 = 2.0e-4
DEFAULT_ONLINE_ETA_MIN = 0.0
DEFAULT_ONLINE_ETA_MAX = 2.0e-3
DEFAULT_ONLINE_C_S = 1.0
DEFAULT_ONLINE_C_F = 1.0
DEFAULT_ONLINE_ADAPTIVE_EPS = 1.0e-9
DEFAULT_ONLINE_LEAK_SIGMA = 1.0e-4
DEFAULT_ONLINE_LAMBDA_C = 0.0
DEFAULT_ONLINE_DELTA_W_MAX = 1.0e-1
DEFAULT_ENABLE_DXD_UPDATE = False
DEFAULT_ONLINE_ALPHA_XDOT = 1.0
DEFAULT_ONLINE_ALPHA_K = 10000.0
DEFAULT_ONLINE_ALPHA_D = 20000.0
DEFAULT_ONLINE_DELTA_XDOT_MAX = [0.010, 0.010, 0.005, 0.10, 0.10, 0.10]
DEFAULT_ONLINE_DELTA_K_MIN = [-30.0] * 6
DEFAULT_ONLINE_DELTA_K_MAX = [30.0] * 6
DEFAULT_ONLINE_DELTA_D_MIN = [-80.0] * 6
DEFAULT_ONLINE_DELTA_D_MAX = [80.0] * 6
DEFAULT_ONLINE_OUTPUT_SAFETY_MODE = "clip_output"
DEFAULT_ENABLE_KD_FORCE_DECAY = True
DEFAULT_KD_FORCE_DECAY_LOW_BAR = 0.25
DEFAULT_KD_FORCE_DECAY_HIGH_BAR = 1.00
DEFAULT_KD_FORCE_DECAY_TAU_MIN_SEC = 0.020
DEFAULT_KD_FORCE_DECAY_TAU_MAX_SEC = 0.120
DEFAULT_KD_FORCE_DECAY_ATTACK_TAU_SEC = 0.010

DEFAULT_RBF_CONFIG_CANDIDATES = (
    PROJECT_ROOT / "result" / "rbf_online_1" / "rbf_weight_init_supervised.json",
    PROJECT_ROOT / "result" / "rbf_online_1" / "rbf_cluster_config.json",
)

RBF_FEATURE_FRAME_DIM = 12
RBF_FORCE_ONLY_FRAME_DIM = 6
RBF_FEATURE_WINDOW_SIZE = 5
RBF_FEATURE_DIM = RBF_FEATURE_FRAME_DIM * RBF_FEATURE_WINDOW_SIZE
RBF_FORCE_ONLY_FEATURE_DIM = RBF_FORCE_ONLY_FRAME_DIM * RBF_FEATURE_WINDOW_SIZE
RBF_FEATURE_MODE_WINDOWED = "windowed_wrench_velocity_error_5x12d"
RBF_FEATURE_MODE_FORCE_ONLY = "windowed_wrench_only_5x6d"
RBF_FEATURE_SAMPLE_PERIOD_SEC = 0.005
RBF_RESIDUAL_UPDATE_PERIOD_SEC = 0.0  # 0 表示每个控制步都重新计算 RBF 输出；输入窗口仍由最近 5*5ms 数据构成。
RBF_MIN_CONTACT_AGE_SEC = 0.025
ONLINE_PARAMETER_NAMES = [
    "dxd_x",
    "dxd_y",
    "dxd_z",
    "dxd_rx",
    "dxd_ry",
    "dxd_rz",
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
]


@dataclass
class OnlineRBFUpdateParams:
    enabled: bool = True
    lambda_e: np.ndarray | None = None
    f_safe_bar: np.ndarray | None = None
    s_dead: float = DEFAULT_ONLINE_S_DEAD
    f_dead: float = DEFAULT_ONLINE_F_DEAD
    eta0: float = DEFAULT_ONLINE_ETA0
    eta_min: float = DEFAULT_ONLINE_ETA_MIN
    eta_max: float = DEFAULT_ONLINE_ETA_MAX
    c_s: float = DEFAULT_ONLINE_C_S
    c_f: float = DEFAULT_ONLINE_C_F
    eps: float = DEFAULT_ONLINE_ADAPTIVE_EPS
    sigma: float = DEFAULT_ONLINE_LEAK_SIGMA
    lambda_c: float = DEFAULT_ONLINE_LAMBDA_C
    delta_W_max: float | np.ndarray = DEFAULT_ONLINE_DELTA_W_MAX
    delta_xdot_max: np.ndarray | None = None
    delta_K_min: np.ndarray | None = None
    delta_K_max: np.ndarray | None = None
    delta_D_min: np.ndarray | None = None
    delta_D_max: np.ndarray | None = None
    output_safety_mode: str = DEFAULT_ONLINE_OUTPUT_SAFETY_MODE
    enable_dxd_update: bool = DEFAULT_ENABLE_DXD_UPDATE
    alpha_xdot: float = DEFAULT_ONLINE_ALPHA_XDOT
    alpha_K: float = DEFAULT_ONLINE_ALPHA_K
    alpha_D: float = DEFAULT_ONLINE_ALPHA_D
    enable_kd_force_decay: bool = DEFAULT_ENABLE_KD_FORCE_DECAY
    kd_force_decay_low_bar: float = DEFAULT_KD_FORCE_DECAY_LOW_BAR
    kd_force_decay_high_bar: float = DEFAULT_KD_FORCE_DECAY_HIGH_BAR
    kd_force_decay_tau_min_sec: float = DEFAULT_KD_FORCE_DECAY_TAU_MIN_SEC
    kd_force_decay_tau_max_sec: float = DEFAULT_KD_FORCE_DECAY_TAU_MAX_SEC
    kd_force_decay_attack_tau_sec: float = DEFAULT_KD_FORCE_DECAY_ATTACK_TAU_SEC


def _vector(value, size: int, name: str, *, positive: bool = False) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        arr = np.full(size, float(arr[0]), dtype=np.float64)
    if arr.size != size:
        raise ValueError(f"`{name}` must be scalar or length-{size}, got {arr.size}.")
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"`{name}` contains NaN or Inf.")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"`{name}` must be strictly positive.")
    return arr


def _clip_like(value, lower, upper):
    return np.minimum(np.maximum(value, lower), upper)


def _smoothstep01(value: float) -> float:
    x = float(np.clip(value, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _update_kd_force_decay_gate(
    *,
    previous_gate: float,
    force_norm_bar: float,
    control_dt: float,
    params: "OnlineRBFUpdateParams",
) -> tuple[float, float, float]:
    if not bool(params.enable_kd_force_decay):
        return 1.0, 1.0, 0.0
    low = max(float(params.kd_force_decay_low_bar), 0.0)
    high = max(float(params.kd_force_decay_high_bar), low + 1e-9)
    target_gate = _smoothstep01((float(force_norm_bar) - low) / (high - low))
    if target_gate < float(previous_gate):
        # 力越小 target_gate 越小，tau 越接近 tau_min，ΔK/ΔD 回零越快。
        tau_min = max(float(params.kd_force_decay_tau_min_sec), 1e-6)
        tau_max = max(float(params.kd_force_decay_tau_max_sec), tau_min)
        tau = tau_min + (tau_max - tau_min) * target_gate
    else:
        # 力重新升高时较快恢复补偿，避免真正接触阶段被过度压小。
        tau = max(float(params.kd_force_decay_attack_tau_sec), 1e-6)
    dt = max(float(control_dt), 0.0)
    alpha = 1.0 if dt <= 0.0 else 1.0 - float(np.exp(-dt / tau))
    gate = float(previous_gate) + alpha * (target_gate - float(previous_gate))
    return float(np.clip(gate, 0.0, 1.0)), float(target_gate), float(tau)


def _build_debug(
    *,
    eta: float,
    norm_s: float,
    norm_force_excess: float,
    V_s: float,
    update_enabled: bool,
    grad_norm: float,
    delta_W_norm: float,
    phi_pred_before,
    phi_pred_after,
    reason: str,
) -> dict:
    return {
        "eta": float(eta),
        "norm_s": float(norm_s),
        "norm_force_excess": float(norm_force_excess),
        "V_s": float(V_s),
        "update_enabled": bool(update_enabled),
        "grad_norm": float(grad_norm),
        "delta_W_norm": float(delta_W_norm),
        "phi_pred_before": np.asarray(phi_pred_before, dtype=np.float64).reshape(18).copy(),
        "phi_pred_after": np.asarray(phi_pred_after, dtype=np.float64).reshape(18).copy(),
        "reason": str(reason),
    }


def update_rbf_weight_online(
    W,
    W0,
    psi,
    F_ext_bar,
    e,
    e_dot,
    M_diag,
    contact_active,
    params: OnlineRBFUpdateParams,
    phi_opt=None,
    lambda_weight=None,
):
    W = np.asarray(W, dtype=np.float64)
    W0 = np.asarray(W0, dtype=np.float64)
    if W.ndim != 2 or W.shape[1] != 18:
        raise ValueError(f"`W` must have shape (N_basis, 18), got {W.shape}.")
    if W0.shape != W.shape:
        raise ValueError(f"`W0` must have shape {W.shape}, got {W0.shape}.")
    n_basis = int(W.shape[0])
    psi = np.asarray(psi, dtype=np.float64).reshape(-1)
    if psi.size != n_basis:
        raise ValueError(f"`psi` must have shape ({n_basis},), got {psi.shape}.")
    F_ext_bar = _vector(F_ext_bar, 6, "F_ext_bar")
    e = _vector(e, 6, "e")
    e_dot = _vector(e_dot, 6, "e_dot")
    M_diag = _vector(M_diag, 6, "M_diag", positive=True)

    lambda_e = _vector(
        np.ones(6) if params.lambda_e is None else params.lambda_e,
        6,
        "lambda_e",
    )
    f_safe_bar = _vector(
        np.zeros(6) if params.f_safe_bar is None else params.f_safe_bar,
        6,
        "f_safe_bar",
    )
    delta_xdot_max = _vector(
        [0.010, 0.010, 0.005, 0.10, 0.10, 0.10]
        if params.delta_xdot_max is None
        else params.delta_xdot_max,
        6,
        "delta_xdot_max",
    )
    delta_K_min = _vector(
        [-30.0] * 6 if params.delta_K_min is None else params.delta_K_min,
        6,
        "delta_K_min",
    )
    delta_K_max = _vector(
        [30.0] * 6 if params.delta_K_max is None else params.delta_K_max,
        6,
        "delta_K_max",
    )
    delta_D_min = _vector(
        [-80.0] * 6 if params.delta_D_min is None else params.delta_D_min,
        6,
        "delta_D_min",
    )
    delta_D_max = _vector(
        [80.0] * 6 if params.delta_D_max is None else params.delta_D_max,
        6,
        "delta_D_max",
    )
    if np.any(delta_K_min > delta_K_max) or np.any(delta_D_min > delta_D_max):
        raise ValueError("Delta min bounds must be <= max bounds.")

    phi_pred_before = W.T @ psi
    force_excess = np.maximum(np.abs(F_ext_bar) - f_safe_bar, 0.0)
    s = e_dot + lambda_e * e
    norm_s = float(np.linalg.norm(s))
    norm_force_excess = float(np.linalg.norm(force_excess))
    # Lyapunov-like evaluation scalar: the online update is meant to reduce s.
    V_s = 0.5 * float(np.dot(M_diag * s, s))
    psi_norm_sq = float(np.dot(psi, psi))

    if not bool(params.enabled):
        return W.copy(), _build_debug(
            eta=0.0,
            norm_s=norm_s,
            norm_force_excess=norm_force_excess,
            V_s=V_s,
            update_enabled=False,
            grad_norm=0.0,
            delta_W_norm=0.0,
            phi_pred_before=phi_pred_before,
            phi_pred_after=phi_pred_before,
            reason="disabled",
        )
    if not bool(contact_active):
        return W.copy(), _build_debug(
            eta=0.0,
            norm_s=norm_s,
            norm_force_excess=norm_force_excess,
            V_s=V_s,
            update_enabled=False,
            grad_norm=0.0,
            delta_W_norm=0.0,
            phi_pred_before=phi_pred_before,
            phi_pred_after=phi_pred_before,
            reason="inactive_contact",
        )
    if norm_s < float(params.s_dead) and norm_force_excess < float(params.f_dead):
        return W.copy(), _build_debug(
            eta=0.0,
            norm_s=norm_s,
            norm_force_excess=norm_force_excess,
            V_s=V_s,
            update_enabled=False,
            grad_norm=0.0,
            delta_W_norm=0.0,
            phi_pred_before=phi_pred_before,
            phi_pred_after=phi_pred_before,
            reason="dead_zone",
        )

    # 误差驱动项：根据接触阶段真实综合误差 s 双向调整 dxd/K/D 输出。
    g_xdot = float(params.alpha_xdot) * (-s)
    g_K = float(params.alpha_K) * (-(e * s) / M_diag)
    g_D = float(params.alpha_D) * (-(e_dot * s) / M_diag)
    if not bool(params.enable_dxd_update):
        g_xdot = np.zeros(6, dtype=np.float64)
    g_phi = np.concatenate([g_xdot, g_K, g_D], axis=0)
    grad_error = np.outer(psi, g_phi)

    # 泄漏项：把 W 拉回离线/半在线初始安全权重 W0，避免长期漂移。
    grad_leak = float(params.sigma) * (W - W0)
    grad = grad_error + grad_leak

    # 复合自适应项：如果有短时域优化标签，则让 W 同时靠近 phi_opt。
    if phi_opt is not None:
        phi_opt = np.asarray(phi_opt, dtype=np.float64).reshape(18)
        label_error = phi_pred_before - phi_opt
        if lambda_weight is not None:
            label_error = _vector(lambda_weight, 18, "lambda_weight") * label_error
        grad += float(params.lambda_c) * np.outer(psi, label_error)

    q = 1.0 + float(params.c_s) * norm_s + float(params.c_f) * norm_force_excess
    eta = float(params.eta0) * q / (float(params.eps) + psi_norm_sq)
    eta = float(np.clip(eta, float(params.eta_min), float(params.eta_max)))
    grad_norm = float(np.linalg.norm(grad))
    W_candidate = W - eta * grad

    # 死区和单步限幅：限制每个控制周期的权重变化，保护真机。
    delta_W_max = np.asarray(params.delta_W_max, dtype=np.float64)
    if delta_W_max.ndim == 0 or delta_W_max.size == 1:
        delta_W_max = np.full(W.shape, float(delta_W_max.reshape(-1)[0]))
    else:
        delta_W_max = delta_W_max.reshape(W.shape)
    if np.any(delta_W_max < 0.0) or np.any(~np.isfinite(delta_W_max)):
        raise ValueError("`delta_W_max` must be non-negative and finite.")
    delta_W = np.clip(W_candidate - W, -delta_W_max, delta_W_max)
    W_new = W + delta_W

    phi_min = np.concatenate([-delta_xdot_max, delta_K_min, delta_D_min], axis=0)
    phi_max = np.concatenate([delta_xdot_max, delta_K_max, delta_D_max], axis=0)
    phi_after = W_new.T @ psi
    safety_mode = str(params.output_safety_mode).strip().lower()
    reason = "updated"
    if np.any(phi_after < phi_min) or np.any(phi_after > phi_max):
        if safety_mode == "rollback":
            W_new = W.copy()
            phi_after = phi_pred_before.copy()
            delta_W = np.zeros_like(W)
            reason = "rollback_output_limit"
        elif safety_mode == "clip_output":
            phi_clipped = _clip_like(phi_after, phi_min, phi_max)
            correction = np.outer(
                psi,
                (phi_clipped - phi_after) / (float(params.eps) + psi_norm_sq),
            )
            W_new = W_new + correction
            phi_after = W_new.T @ psi
            delta_W = W_new - W
            reason = "projected_output_clip"
        else:
            raise ValueError("`output_safety_mode` must be 'rollback' or 'clip_output'.")

    return W_new, _build_debug(
        eta=eta,
        norm_s=norm_s,
        norm_force_excess=norm_force_excess,
        V_s=V_s,
        update_enabled=True,
        grad_norm=grad_norm,
        delta_W_norm=float(np.linalg.norm(delta_W)),
        phi_pred_before=phi_pred_before,
        phi_pred_after=phi_after,
        reason=reason,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run RL policy with RBFNN admittance compensation and online adaptive W updates."
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--auto-dir", type=Path, default=DEFAULT_AUTO_DIR)
    parser.add_argument("--actor-path", type=Path, default=DEFAULT_BASELINE_ACTOR_PATH)
    parser.add_argument("--policy-arch", choices=("mlp", "tcn"), default=DEFAULT_POLICY_ARCH)
    parser.add_argument("--mlp-history-len", type=int, default=DEFAULT_MLP_HISTORY_LEN)
    parser.add_argument("--tcn-history-len", type=int, default=DEFAULT_TCN_HISTORY_LEN)
    parser.add_argument("--mlp-hidden-dim", type=int, default=DEFAULT_MLP_HIDDEN_DIM)
    parser.add_argument("--num-evals", "--max-loops", dest="num_evals", type=int, default=DEFAULT_NUM_EVALS)
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--rbf-config-path", type=Path, default=None)
    parser.add_argument(
        "--enable-rbf-online-update",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_RBF_ONLINE_UPDATE,
        help=(
            "Enable online adaptive W updates inside the RBFNN compensator. "
            "Use --no-enable-rbf-online-update to keep W fixed."
        ),
    )
    parser.add_argument(
        "--enable-rbf-correction",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_RBF_CORRECTION,
        help="Apply RBFNN residual compensation to the real admittance controller.",
    )
    parser.add_argument(
        "--rbf-force-only-input",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_RBF_FORCE_ONLY_INPUT,
        help=(
            "Use only the 5-frame force/wrench history as RBF input "
            "(5*6D), dropping the velocity-error ecn part."
        ),
    )
    parser.add_argument("--enable-online-admittance-optimization", action=argparse.BooleanOptionalAction, default=DEFAULT_ENABLE_ONLINE_ADMITTANCE_OPTIMIZATION)
    parser.add_argument("--enable-free-space-tracking-compensation", action=argparse.BooleanOptionalAction, default=DEFAULT_ENABLE_FREE_SPACE_TRACKING_COMPENSATION)
    parser.add_argument("--tracking-compensation-gain", nargs="+", type=float, default=DEFAULT_TRACKING_COMPENSATION_GAIN)
    parser.add_argument("--tracking-compensation-max", nargs="+", type=float, default=DEFAULT_TRACKING_COMPENSATION_MAX)
    parser.add_argument("--vise-pose-xy-random-radius-min", type=float, default=DEFAULT_VISE_POSE_XY_RANDOM_RADIUS_MIN)
    parser.add_argument("--vise-pose-xy-random-radius", type=float, default=DEFAULT_VISE_POSE_XY_RANDOM_RADIUS)
    parser.add_argument("--failure-objective", type=float, default=paper.DEFAULT_FAILURE_OBJECTIVE)
    parser.add_argument("--wrench-limit-objective-penalty", type=float, default=paper.DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY)
    parser.add_argument("--pre-reset-sleep-sec", type=float, default=paper.DEFAULT_PRE_RESET_SLEEP_SEC)
    parser.add_argument("--sleep-between-steps-sec", type=float, default=paper.DEFAULT_SLEEP_BETWEEN_STEPS_SEC)
    parser.add_argument("--reset-node-check-max-attempts", type=int, default=paper.DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS)
    parser.add_argument("--reset-node-check-retry-delay-sec", type=float, default=paper.DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC)
    parser.add_argument("--keep-going-on-rollout-failure", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument("--lambda-e", nargs="+", type=float, default=DEFAULT_ONLINE_LAMBDA_E)
    parser.add_argument("--f-safe-bar", nargs="+", type=float, default=DEFAULT_ONLINE_F_SAFE_BAR)
    parser.add_argument("--s-dead", type=float, default=DEFAULT_ONLINE_S_DEAD)
    parser.add_argument("--f-dead", type=float, default=DEFAULT_ONLINE_F_DEAD)
    parser.add_argument("--eta0", type=float, default=DEFAULT_ONLINE_ETA0)
    parser.add_argument("--eta-min", type=float, default=DEFAULT_ONLINE_ETA_MIN)
    parser.add_argument("--eta-max", type=float, default=DEFAULT_ONLINE_ETA_MAX)
    parser.add_argument("--c-s", type=float, default=DEFAULT_ONLINE_C_S)
    parser.add_argument("--c-f", type=float, default=DEFAULT_ONLINE_C_F)
    parser.add_argument("--adaptive-eps", type=float, default=DEFAULT_ONLINE_ADAPTIVE_EPS)
    parser.add_argument("--leak-sigma", type=float, default=DEFAULT_ONLINE_LEAK_SIGMA)
    parser.add_argument("--lambda-c", type=float, default=DEFAULT_ONLINE_LAMBDA_C)
    parser.add_argument("--delta-W-max", type=float, default=DEFAULT_ONLINE_DELTA_W_MAX)
    parser.add_argument("--delta-xdot-max", nargs="+", type=float, default=DEFAULT_ONLINE_DELTA_XDOT_MAX)
    parser.add_argument("--delta-K-min", nargs="+", type=float, default=DEFAULT_ONLINE_DELTA_K_MIN)
    parser.add_argument("--delta-K-max", nargs="+", type=float, default=DEFAULT_ONLINE_DELTA_K_MAX)
    parser.add_argument("--delta-D-min", nargs="+", type=float, default=DEFAULT_ONLINE_DELTA_D_MIN)
    parser.add_argument("--delta-D-max", nargs="+", type=float, default=DEFAULT_ONLINE_DELTA_D_MAX)
    parser.add_argument(
        "--enable-dxd-update",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_DXD_UPDATE,
        help="Allow online W updates to change dxd residual columns. Disabled by default for K/D-only adaptation.",
    )
    parser.add_argument("--alpha-xdot", type=float, default=DEFAULT_ONLINE_ALPHA_XDOT)
    parser.add_argument("--alpha-K", type=float, default=DEFAULT_ONLINE_ALPHA_K)
    parser.add_argument("--alpha-D", type=float, default=DEFAULT_ONLINE_ALPHA_D)
    parser.add_argument(
        "--enable-kd-force-decay",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_KD_FORCE_DECAY,
        help=(
            "Smoothly decay applied RBF ΔK/ΔD toward zero when normalized F_ext becomes small."
        ),
    )
    parser.add_argument(
        "--kd-force-decay-low-bar",
        type=float,
        default=DEFAULT_KD_FORCE_DECAY_LOW_BAR,
        help="Normalized ||F_ext_bar|| below which the ΔK/ΔD decay target is zero.",
    )
    parser.add_argument(
        "--kd-force-decay-high-bar",
        type=float,
        default=DEFAULT_KD_FORCE_DECAY_HIGH_BAR,
        help="Normalized ||F_ext_bar|| above which the ΔK/ΔD decay target is one.",
    )
    parser.add_argument(
        "--kd-force-decay-tau-min-sec",
        type=float,
        default=DEFAULT_KD_FORCE_DECAY_TAU_MIN_SEC,
        help="Fastest release time constant for ΔK/ΔD decay when force is near zero.",
    )
    parser.add_argument(
        "--kd-force-decay-tau-max-sec",
        type=float,
        default=DEFAULT_KD_FORCE_DECAY_TAU_MAX_SEC,
        help="Slowest release time constant for ΔK/ΔD decay when force is near the high threshold.",
    )
    parser.add_argument(
        "--kd-force-decay-attack-tau-sec",
        type=float,
        default=DEFAULT_KD_FORCE_DECAY_ATTACK_TAU_SEC,
        help="Rise time constant for restoring ΔK/ΔD when force grows again.",
    )
    parser.add_argument(
        "--output-safety-mode",
        choices=("rollback", "clip_output"),
        default=DEFAULT_ONLINE_OUTPUT_SAFETY_MODE,
    )
    return parser.parse_args()


def resolve_paths(args):
    args.result_dir = Path(args.result_dir)
    args.auto_dir = args.result_dir / "auto_run_rbf_online" if Path(args.auto_dir) == DEFAULT_AUTO_DIR else Path(args.auto_dir)
    args.summary_log_path = args.auto_dir / "rbf_online_summary.csv"
    args.state_path = args.auto_dir / "rbf_online_state.json"
    args.actor_path = Path(args.actor_path)
    args.num_evals = max(1, int(args.num_evals))
    args.vise_pose_xy_random_radius = max(float(args.vise_pose_xy_random_radius), 0.0)
    args.vise_pose_xy_random_radius_min = max(float(args.vise_pose_xy_random_radius_min), 0.0)
    if args.vise_pose_xy_random_radius <= 0.0:
        args.vise_pose_xy_random_radius_min = 0.0
    else:
        args.vise_pose_xy_random_radius_min = min(
            args.vise_pose_xy_random_radius_min,
            args.vise_pose_xy_random_radius,
        )


def _policy_history_len(args):
    return int(args.mlp_history_len) if args.policy_arch == "mlp" else int(args.tcn_history_len)


def _rbf_force_only_input(args) -> bool:
    return bool(getattr(args, "rbf_force_only_input", DEFAULT_RBF_FORCE_ONLY_INPUT))


def _rbf_feature_frame_dim(args) -> int:
    return RBF_FORCE_ONLY_FRAME_DIM if _rbf_force_only_input(args) else RBF_FEATURE_FRAME_DIM


def _rbf_feature_dim(args) -> int:
    return int(_rbf_feature_frame_dim(args) * RBF_FEATURE_WINDOW_SIZE)


def _rbf_feature_mode(args) -> str:
    return RBF_FEATURE_MODE_FORCE_ONLY if _rbf_force_only_input(args) else RBF_FEATURE_MODE_WINDOWED


def _force_only_window_indices(source_feature_dim: int) -> np.ndarray:
    if int(source_feature_dim) != RBF_FEATURE_DIM:
        raise ValueError(
            "Force-only projection expects a 60D source feature window, "
            f"got {source_feature_dim}D."
        )
    indices = []
    for frame_idx in range(RBF_FEATURE_WINDOW_SIZE):
        start = frame_idx * RBF_FEATURE_FRAME_DIM
        indices.extend(range(start, start + RBF_FORCE_ONLY_FRAME_DIM))
    return np.asarray(indices, dtype=np.int64)


class _PolicyDimensionDebugWrapper:
    def __init__(self, policy, *, expected_obs_dim: int, expected_action_dim: int, name: str):
        self._policy = policy
        self.expected_obs_dim = int(expected_obs_dim)
        self.expected_action_dim = int(expected_action_dim)
        self.name = str(name)
        self._printed_first_shape = False

    def __getattr__(self, item):
        return getattr(self._policy, item)

    def act(self, obs, *args, **kwargs):
        obs_array = np.asarray(obs)
        obs_size = int(obs_array.size)
        if obs_size != self.expected_obs_dim:
            raise ValueError(
                f"{self.name} observation dimension mismatch: expected "
                f"{self.expected_obs_dim} elements, got {obs_size}; "
                f"raw obs shape={obs_array.shape}."
            )
        if not self._printed_first_shape:
            print(
                f"[policy preflight] {self.name} obs_shape={obs_array.shape} "
                f"obs_size={obs_size} expected_action_dim={self.expected_action_dim}"
            )
            self._printed_first_shape = True
        action_info = self._policy.act(obs, *args, **kwargs)
        if isinstance(action_info, dict) and "raw_action" in action_info:
            action_size = int(np.asarray(action_info["raw_action"]).size)
            if action_size != self.expected_action_dim:
                raise ValueError(
                    f"{self.name} action dimension mismatch: expected "
                    f"{self.expected_action_dim}, got {action_size}."
                )
        return action_info


def _build_policy_from_env(env, args, rollout):
    if args.policy_arch == "mlp":
        policy = MLPActorDeployer(
            state_dim=env.single_obs_dim,
            action_dim=env.action_dim,
            hidden_dim=int(args.mlp_hidden_dim),
            action_min=env.action_range[0],
            action_max=env.action_range[1],
            actor_path=args.actor_path,
            device=rollout.POLICY_DEVICE,
            deterministic=bool(env.config.get("deterministic", True)),
        )
        expected_obs_dim = int(env.obs_dim)
    else:
        action_min, action_max = env.action_range
        policy = TCNActorDeployer(
            kin_dim=env.kin_obs_dim,
            force_dim=env.force_obs_dim,
            action_dim=env.action_dim,
            history_len=env.history_len,
            action_min=action_min,
            action_max=action_max,
            actor_path=args.actor_path,
            device=rollout.POLICY_DEVICE,
            deterministic=bool(env.config.get("deterministic", True)),
        )
        expected_obs_dim = int(env.obs_dim)
    return _PolicyDimensionDebugWrapper(
        policy,
        expected_obs_dim=expected_obs_dim,
        expected_action_dim=int(env.action_dim),
        name=str(args.policy_arch),
    )


def validate_online_runtime_dimensions(*, env, rbf_config: dict, args) -> None:
    expected_single_obs_dim = 18
    expected_obs_dim = int(_policy_history_len(args)) * expected_single_obs_dim
    actual_obs_dim = int(getattr(env, "obs_dim", -1))
    if int(env.single_obs_dim) != expected_single_obs_dim or actual_obs_dim != expected_obs_dim:
        raise ValueError(
            "Policy/env observation dimensions are inconsistent: "
            f"single_obs_dim={env.single_obs_dim}, obs_dim={actual_obs_dim}, "
            f"expected_obs_dim={expected_obs_dim}, history_len={_policy_history_len(args)}."
        )

    comp = env.rbf_admittance_compensator
    centers_shape = np.asarray(rbf_config.get("centers", []), dtype=np.float64).shape
    weights_shape = np.asarray(comp.weights, dtype=np.float64).shape
    expected_feature_dim = _rbf_feature_dim(args)
    if int(comp.feature_dim) != expected_feature_dim or int(comp.parameter_dim) != 18:
        raise ValueError(
            f"RBF online demo requires feature_dim={expected_feature_dim} and parameter_dim=18, "
            f"got feature_dim={comp.feature_dim}, parameter_dim={comp.parameter_dim}."
        )
    if tuple(comp.selected_parameter_names) != tuple(ONLINE_PARAMETER_NAMES):
        raise ValueError(
            "RBF selected parameter order mismatch: expected "
            f"{ONLINE_PARAMETER_NAMES}, got {list(comp.selected_parameter_names)}."
        )
    print(
        "[dimension check] "
        f"policy_arch={args.policy_arch} history_len={env.history_len} "
        f"obs_dim={env.obs_dim} action_dim={env.action_dim} | "
        f"rbf_centers={centers_shape} rbf_weights={weights_shape} "
        f"rbf_feature_dim={comp.feature_dim} rbf_parameter_dim={comp.parameter_dim}"
    )


def install_online_csv_logger(rollout, *, feature_dim: int) -> None:
    base_logger = getattr(
        rollout,
        "_RBF_ONLINE_ORIGINAL_CSV_LOGGER",
        rollout.RBFInputCsvLogger,
    )
    if not hasattr(rollout, "_RBF_ONLINE_ORIGINAL_CSV_LOGGER"):
        rollout._RBF_ONLINE_ORIGINAL_CSV_LOGGER = base_logger

    def _vector_column_names(prefix: str, size: int) -> list[str]:
        return [f"{prefix}_{idx}" for idx in range(int(size))]

    class OnlineRBFInputCsvLogger(base_logger):
        VECTOR_SPECS = tuple(
            (
                prefix,
                int(feature_dim)
                if prefix in {"rbf_feature_z_raw", "rbf_feature_z"}
                else size,
            )
            for prefix, size in base_logger.VECTOR_SPECS
        )
        ONLINE_VECTOR_SPECS = (
            ("rbf_online_phi_pred_before", 18),
            ("rbf_online_phi_pred_after", 18),
            ("rbf_online_phi_delta", 18),
        )

        def _build_fieldnames(self):
            fieldnames = super()._build_fieldnames()
            fieldnames.extend(
                [
                    "rbf_feature_window_ready",
                    "rbf_online_update_enabled",
                    "rbf_online_eta",
                    "rbf_online_delta_W_norm",
                    "rbf_online_grad_norm",
                    "rbf_online_norm_s",
                    "rbf_online_V_s",
                    "rbf_online_norm_force_excess",
                    "rbf_kd_force_decay_enabled",
                    "rbf_kd_force_decay_gate",
                    "rbf_kd_force_decay_target",
                    "rbf_kd_force_decay_tau_sec",
                    "rbf_kd_force_decay_force_norm_bar",
                    "rbf_online_reason",
                ]
            )
            for prefix, size in self.ONLINE_VECTOR_SPECS:
                fieldnames.extend(_vector_column_names(prefix, size))
            return fieldnames

        def log_step(self, *, step_idx, step_info, done):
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
                "rbf_contact_hold_timer_sec": float(
                    step_info.get("rbf_contact_hold_timer_sec", 0.0)
                ),
                "rbf_feature_mode": str(step_info.get("rbf_feature_mode", "")),
                "wrench_world_norm": float(step_info.get("wrench_world_norm", 0.0)),
                "velocity_error_norm": float(step_info.get("velocity_error_norm", 0.0)),
                "actual_twist_norm": float(step_info.get("actual_twist_norm", 0.0)),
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
                    values = np.asarray(
                        step_info.get(prefix, np.zeros(size)),
                        dtype=np.float64,
                    ).reshape(-1)
                if values.size != size:
                    raise ValueError(
                        f"`{prefix}` size mismatch: expected {size}, got {values.size}."
                    )
                for column_name, value in zip(_vector_column_names(prefix, size), values):
                    row[column_name] = float(value)

            online_debug = step_info.get("rbf_online_update") or {}
            phi_before = np.asarray(
                online_debug.get("phi_pred_before", np.zeros(18)),
                dtype=np.float64,
            ).reshape(18)
            phi_after = np.asarray(
                online_debug.get("phi_pred_after", np.zeros(18)),
                dtype=np.float64,
            ).reshape(18)
            row.update(
                {
                    "rbf_feature_window_ready": int(
                        bool(step_info.get("rbf_feature_window_ready", False))
                    ),
                    "rbf_online_update_enabled": int(
                        bool(step_info.get("rbf_online_update_enabled", False))
                    ),
                    "rbf_online_eta": float(step_info.get("rbf_online_eta", 0.0)),
                    "rbf_online_delta_W_norm": float(
                        step_info.get("rbf_online_delta_W_norm", 0.0)
                    ),
                    "rbf_online_grad_norm": float(
                        step_info.get("rbf_online_grad_norm", 0.0)
                    ),
                    "rbf_online_norm_s": float(step_info.get("rbf_online_norm_s", 0.0)),
                    "rbf_online_V_s": float(step_info.get("rbf_online_V_s", 0.0)),
                    "rbf_online_norm_force_excess": float(
                        step_info.get("rbf_online_norm_force_excess", 0.0)
                    ),
                    "rbf_kd_force_decay_enabled": int(
                        bool(step_info.get("rbf_kd_force_decay_enabled", False))
                    ),
                    "rbf_kd_force_decay_gate": float(
                        step_info.get("rbf_kd_force_decay_gate", 1.0)
                    ),
                    "rbf_kd_force_decay_target": float(
                        step_info.get("rbf_kd_force_decay_target", 1.0)
                    ),
                    "rbf_kd_force_decay_tau_sec": float(
                        step_info.get("rbf_kd_force_decay_tau_sec", 0.0)
                    ),
                    "rbf_kd_force_decay_force_norm_bar": float(
                        step_info.get("rbf_kd_force_decay_force_norm_bar", 0.0)
                    ),
                    "rbf_online_reason": str(step_info.get("rbf_online_reason", "")),
                }
            )
            for prefix, values in [
                ("rbf_online_phi_pred_before", phi_before),
                ("rbf_online_phi_pred_after", phi_after),
                ("rbf_online_phi_delta", phi_after - phi_before),
            ]:
                for column_name, value in zip(_vector_column_names(prefix, 18), values):
                    row[column_name] = float(value)
            self._writer.writerow(row)
            self._file.flush()
            return row

    rollout.RBFInputCsvLogger = OnlineRBFInputCsvLogger


def resolve_rbf_config_path(args) -> Path:
    if args.rbf_config_path is not None:
        path = Path(args.rbf_config_path)
        if not path.exists():
            raise FileNotFoundError(f"RBF config not found: {path}")
        return path
    for path in DEFAULT_RBF_CONFIG_CANDIDATES:
        if Path(path).exists():
            return Path(path)
    raise FileNotFoundError(
        "No RBF initial config found. Provide --rbf-config-path or create one of: "
        + ", ".join(str(path) for path in DEFAULT_RBF_CONFIG_CANDIDATES)
    )


def _reorder_or_expand_weights(config: dict, target_names: list[str], *, feature_dim: int) -> np.ndarray:
    centers = np.asarray(config.get("centers", []), dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != int(feature_dim):
        raise ValueError(
            f"This online adaptive demo expects {int(feature_dim)}D RBF centers. "
            f"Got centers shape {centers.shape}. Regenerate/load a {int(feature_dim)}D RBF config."
        )
    current_names = list(config.get("parameter_names", []))
    if not current_names:
        raise ValueError("RBF config must contain `parameter_names`.")
    raw_weights = np.asarray(config.get("weights", []), dtype=np.float64)
    raw_weights = raw_weights.reshape(centers.shape[0], len(current_names))
    weights = np.zeros((centers.shape[0], len(target_names)), dtype=np.float64)
    for idx, name in enumerate(current_names):
        if name in target_names:
            weights[:, target_names.index(name)] = raw_weights[:, idx]
    return weights


def prepare_rbf_config_for_online(config: dict, args) -> dict:
    config = dict(config)
    target_feature_dim = _rbf_feature_dim(args)
    centers = np.asarray(config.get("centers", []), dtype=np.float64)
    if centers.ndim == 1 and centers.size > 0:
        centers = centers.reshape(1, -1)
    if centers.ndim != 2 or centers.shape[1] <= 0:
        raise ValueError("RBF config must contain a non-empty 2D `centers` array.")
    widths = np.asarray(config.get("widths", []), dtype=np.float64)
    if widths.ndim == 1 and widths.size > 0:
        widths = widths.reshape(1, -1)
    if widths.shape != centers.shape:
        raise ValueError(
            "`widths` must have the same shape as `centers`, "
            f"got {widths.shape} vs {centers.shape}."
        )

    scales = np.asarray(
        config.get("feature_scales", np.ones(centers.shape[1])),
        dtype=np.float64,
    ).reshape(-1)
    if scales.size != centers.shape[1]:
        scales = np.ones(centers.shape[1], dtype=np.float64)

    if _rbf_force_only_input(args) and centers.shape[1] == RBF_FEATURE_DIM:
        force_indices = _force_only_window_indices(centers.shape[1])
        centers = centers[:, force_indices]
        widths = widths[:, force_indices]
        scales = scales[force_indices]

    if centers.shape[1] != target_feature_dim:
        raise ValueError(
            f"This online adaptive demo now uses {target_feature_dim}D windowed RBF "
            f"features; got centers shape {centers.shape}."
        )
    config["centers"] = centers.tolist()
    config["widths"] = widths.tolist()
    config["enabled"] = True
    config["apply_to_control"] = bool(args.enable_rbf_correction)
    config["feature_mode"] = _rbf_feature_mode(args)
    config["feature_window_size"] = RBF_FEATURE_WINDOW_SIZE
    config["feature_sample_period_sec"] = RBF_FEATURE_SAMPLE_PERIOD_SEC
    config["residual_update_period_sec"] = RBF_RESIDUAL_UPDATE_PERIOD_SEC
    config["min_contact_age_for_rbf_sec"] = RBF_MIN_CONTACT_AGE_SEC
    weights_online = _reorder_or_expand_weights(
        config,
        ONLINE_PARAMETER_NAMES,
        feature_dim=target_feature_dim,
    )
    config["parameter_names"] = list(ONLINE_PARAMETER_NAMES)
    config["weights"] = weights_online.tolist()
    config["gamma"] = [1.0] * 18
    config["lambda"] = [0.0] * 18
    config["inactive_lambda"] = [0.0] * 18
    config["delta_max"] = (
        _vector(args.delta_xdot_max, 6, "delta_xdot_max").tolist()
        + np.maximum(
            np.abs(_vector(args.delta_K_min, 6, "delta_K_min")),
            np.abs(_vector(args.delta_K_max, 6, "delta_K_max")),
        ).tolist()
        + np.maximum(
            np.abs(_vector(args.delta_D_min, 6, "delta_D_min")),
            np.abs(_vector(args.delta_D_max, 6, "delta_D_max")),
        ).tolist()
    )
    config["theta_min"] = (
        (-_vector(args.delta_xdot_max, 6, "delta_xdot_max")).tolist()
        + [40.0] * 6
        + [120.0] * 6
    )
    config["theta_max"] = (
        _vector(args.delta_xdot_max, 6, "delta_xdot_max").tolist()
        + [220.0] * 6
        + [600.0] * 6
    )
    config["feature_scales"] = np.maximum(scales, 1e-9).tolist()
    return config


def build_env_config(args, rbf_config: dict):
    rollout = paper.load_rollout_demo()
    total_steps = rollout.compute_total_steps(rollout.RUN_DURATION_SEC, rollout.POLICY_PERIOD_SEC)
    env_config = copy.deepcopy(rollout.ENV_CONFIG)
    env_config["step_max"] = max(int(env_config.get("step_max", 0)), total_steps)
    env_config["history_len"] = _policy_history_len(args)
    env_config["kin_obs_dim"] = 12
    env_config["force_obs_dim"] = 6
    env_config["action_dim"] = 12
    env_config["execution_error_compensation_gain_xyz"] = (
        baseline._six_list(args.tracking_compensation_gain, name="tracking_compensation_gain")
        if bool(args.enable_free_space_tracking_compensation)
        else [0.0] * 6
    )
    env_config["execution_error_compensation_max_mps_xyz"] = baseline._six_list(
        args.tracking_compensation_max,
        name="tracking_compensation_max",
    )
    env_config["execution_error_compensation_clip_to_action_range"] = False
    env_config["execution_error_compensation_disable_during_contact"] = True
    env_config["admittance_compensation_mode"] = (
        "online_admittance_opt"
        if bool(args.enable_online_admittance_optimization)
        else "rbf"
    )
    env_config["online_admittance_optimization"] = {
        "enabled": bool(args.enable_online_admittance_optimization),
        "apply_to_control": bool(args.enable_online_admittance_optimization),
    }
    env_config["rbf_admittance_compensation"] = dict(rbf_config)
    env_config["rbf_config_paths"] = []
    env_config["rbf_cluster_config_path"] = ""
    return env_config


def make_online_params(args) -> OnlineRBFUpdateParams:
    return OnlineRBFUpdateParams(
        enabled=bool(args.enable_rbf_online_update),
        lambda_e=_vector(args.lambda_e, 6, "lambda_e"),
        f_safe_bar=_vector(args.f_safe_bar, 6, "f_safe_bar"),
        s_dead=float(args.s_dead),
        f_dead=float(args.f_dead),
        eta0=float(args.eta0),
        eta_min=float(args.eta_min),
        eta_max=float(args.eta_max),
        c_s=float(args.c_s),
        c_f=float(args.c_f),
        eps=float(args.adaptive_eps),
        sigma=float(args.leak_sigma),
        lambda_c=float(args.lambda_c),
        delta_W_max=float(args.delta_W_max),
        delta_xdot_max=_vector(args.delta_xdot_max, 6, "delta_xdot_max"),
        delta_K_min=_vector(args.delta_K_min, 6, "delta_K_min"),
        delta_K_max=_vector(args.delta_K_max, 6, "delta_K_max"),
        delta_D_min=_vector(args.delta_D_min, 6, "delta_D_min"),
        delta_D_max=_vector(args.delta_D_max, 6, "delta_D_max"),
        output_safety_mode=str(args.output_safety_mode),
        enable_dxd_update=bool(args.enable_dxd_update),
        alpha_xdot=float(args.alpha_xdot),
        alpha_K=float(args.alpha_K),
        alpha_D=float(args.alpha_D),
        enable_kd_force_decay=bool(args.enable_kd_force_decay),
        kd_force_decay_low_bar=max(float(args.kd_force_decay_low_bar), 0.0),
        kd_force_decay_high_bar=max(float(args.kd_force_decay_high_bar), 0.0),
        kd_force_decay_tau_min_sec=max(float(args.kd_force_decay_tau_min_sec), 1e-6),
        kd_force_decay_tau_max_sec=max(float(args.kd_force_decay_tau_max_sec), 1e-6),
        kd_force_decay_attack_tau_sec=max(float(args.kd_force_decay_attack_tau_sec), 1e-6),
    )


def install_online_weight_update(env, params: OnlineRBFUpdateParams):
    comp = env.rbf_admittance_compensator
    if int(comp.parameter_dim) != 18:
        raise ValueError(
            "Online adaptive RBF requires parameter_dim=18 with "
            "[dxd, K, D] outputs."
        )
    W0 = np.asarray(comp.weights, dtype=np.float64).reshape(comp.num_basis, 18).copy()
    original_compute = comp.compute
    original_reset = comp.reset
    comp.online_kd_force_decay_gate = 0.0

    def reset_with_online_decay(self, *args, **kwargs):
        self.online_kd_force_decay_gate = 0.0
        return original_reset(*args, **kwargs)

    def compute_with_online(self, **kwargs):
        k_applied, d_applied, dxd_correction_local, info = original_compute(**kwargs)
        info = dict(info)
        psi = np.asarray(info.get("rbf_basis_activation", np.zeros(self.num_basis)), dtype=np.float64).reshape(-1)
        feature_dim = int(getattr(self, "feature_dim", RBF_FEATURE_DIM))
        frame_dim = int(getattr(self, "window_feature_frame_dim", RBF_FEATURE_FRAME_DIM))
        z_bar = np.asarray(
            info.get("rbf_feature_z", np.zeros(feature_dim)),
            dtype=np.float64,
        ).reshape(-1)
        latest_frame_bar = (
            z_bar[-frame_dim:]
            if z_bar.size >= frame_dim
            else np.zeros(frame_dim, dtype=np.float64)
        )
        F_ext_bar = latest_frame_bar[:6]
        force_norm_bar = float(np.linalg.norm(F_ext_bar))
        control_dt = float(kwargs.get("control_dt") or 0.002)
        previous_gate = float(getattr(self, "online_kd_force_decay_gate", 0.0))
        decay_gate, decay_target, decay_tau = _update_kd_force_decay_gate(
            previous_gate=previous_gate,
            force_norm_bar=force_norm_bar,
            control_dt=control_dt,
            params=params,
        )
        self.online_kd_force_decay_gate = decay_gate

        # 输出层安全衰减：力变小时只让 ΔK/ΔD 平滑回零，不改 RBF 的 W 和 dxd 输出。
        nominal_k = np.asarray(kwargs["nominal_k"], dtype=np.float64).reshape(6)
        nominal_d = np.asarray(kwargs["nominal_d"], dtype=np.float64).reshape(6)
        k_residual = np.asarray(k_applied, dtype=np.float64).reshape(6) - nominal_k
        d_residual = np.asarray(d_applied, dtype=np.float64).reshape(6) - nominal_d
        k_applied = nominal_k + decay_gate * k_residual
        d_applied = nominal_d + decay_gate * d_residual
        if "rbf_delta_theta_selected" in info:
            delta_theta_selected = np.asarray(
                info["rbf_delta_theta_selected"],
                dtype=np.float64,
            ).reshape(-1).copy()
            if delta_theta_selected.size >= 18:
                delta_theta_selected[6:12] *= decay_gate
                delta_theta_selected[12:18] *= decay_gate
                info["rbf_delta_theta_selected"] = delta_theta_selected
                info["rbf_theta_residual_selected"] = delta_theta_selected.copy()
                if "rbf_theta_base_selected" in info:
                    theta_base_selected = np.asarray(
                        info["rbf_theta_base_selected"],
                        dtype=np.float64,
                    ).reshape(-1)
                    if theta_base_selected.size == delta_theta_selected.size:
                        info["rbf_theta_selected"] = (
                            theta_base_selected + delta_theta_selected
                        )
                        self.theta_selected = np.asarray(
                            info["rbf_theta_selected"],
                            dtype=np.float64,
                        ).copy()
        info["rbf_k_applied"] = k_applied.copy()
        info["rbf_d_applied"] = d_applied.copy()
        info["rbf_kd_force_decay_enabled"] = bool(params.enable_kd_force_decay)
        info["rbf_kd_force_decay_gate"] = float(decay_gate)
        info["rbf_kd_force_decay_target"] = float(decay_target)
        info["rbf_kd_force_decay_tau_sec"] = float(decay_tau)
        info["rbf_kd_force_decay_force_norm_bar"] = float(force_norm_bar)

        actual_pose_w = np.asarray(kwargs["actual_pose_w"], dtype=np.float64).reshape(7)
        rot_world_from_local = quat2mat_wxyz(actual_pose_w[3:])
        x_error_w = np.asarray(env.eef_dn_controller.x_c - env.xd, dtype=np.float64).reshape(6)
        x_c_dot_w = np.asarray(env.eef_dn_controller.x_c_dot, dtype=np.float64).reshape(6)
        x_error_local = _rotate_spatial_to_local(rot_world_from_local, x_error_w)
        x_dot_d_app_local = (
            np.asarray(kwargs["desired_twist_local"], dtype=np.float64).reshape(6)
            + np.asarray(dxd_correction_local, dtype=np.float64).reshape(6)
        )
        x_dot_c_local = _rotate_spatial_to_local(rot_world_from_local, x_c_dot_w)
        e_dot_local = x_dot_c_local - x_dot_d_app_local
        M_diag = np.diag(env.eef_dn_controller.Md).astype(np.float64, copy=False)
        contact_active = bool(info.get("rbf_contact_active", False)) and bool(
            info.get("rbf_feature_window_ready", False)
        )
        wrench_world = np.asarray(kwargs["wrench_world"], dtype=np.float64).reshape(6)
        if (
            env.stop_wrench_norm_threshold is not None
            and float(np.linalg.norm(wrench_world)) > float(env.stop_wrench_norm_threshold)
        ):
            contact_active = False

        W_new, online_debug = update_rbf_weight_online(
            self.weights,
            W0,
            psi,
            F_ext_bar,
            x_error_local,
            e_dot_local,
            M_diag,
            contact_active,
            params,
        )
        self.weights = W_new.copy()
        info["rbf_online_update"] = online_debug
        info["rbf_online_update_enabled"] = bool(online_debug["update_enabled"])
        info["rbf_online_eta"] = float(online_debug["eta"])
        info["rbf_online_delta_W_norm"] = float(online_debug["delta_W_norm"])
        info["rbf_online_grad_norm"] = float(online_debug["grad_norm"])
        info["rbf_online_norm_s"] = float(online_debug["norm_s"])
        info["rbf_online_V_s"] = float(online_debug["V_s"])
        info["rbf_online_norm_force_excess"] = float(online_debug["norm_force_excess"])
        info["rbf_online_reason"] = str(online_debug["reason"])
        self.last_info = info
        return k_applied, d_applied, dxd_correction_local, info

    comp.compute = types.MethodType(compute_with_online, comp)
    comp.reset = types.MethodType(reset_with_online_decay, comp)
    comp.online_adaptive_W0 = W0
    return W0


def atomic_write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def append_summary_row(path: Path, row: dict):
    fieldnames = [
        "run_id",
        "started_at",
        "num_evals",
        "objective_mean",
        "success_rate",
        "peak_contact_force_mean",
        "peak_contact_force_max",
        "online_updates",
        "online_projected_steps",
        "online_delta_weight_norm",
        "V_s_mean",
        "V_s_next_after_update_delta_mean",
        "V_s_next_after_update_decrease_ratio",
        "max_abs_phi_K",
        "max_abs_phi_D",
        "failure_reasons",
        "details_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size <= 0
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            existing_header = next(reader, [])
        if existing_header != fieldnames:
            backup_path = path.with_name(
                f"{path.stem}_backup_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}"
            )
            path.rename(backup_path)
            print(f"summary header changed, backed up old summary to {backup_path}")
            write_header = True
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fieldnames})


def _parse_csv_bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_float_or_nan(value) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return parsed if np.isfinite(parsed) else float("nan")


def _row_world_force_norm(row: dict) -> float:
    force = np.array(
        [_parse_float_or_nan(row.get(f"wrench_world_{idx}")) for idx in range(3)],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(force)):
        return float("nan")
    return float(np.linalg.norm(force))


def _finite_summary(values) -> dict:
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


def _vector_from_row(row: dict, prefix: str, size: int) -> np.ndarray:
    return np.asarray(
        [_parse_float_or_nan(row.get(f"{prefix}_{idx}")) for idx in range(size)],
        dtype=np.float64,
    )


def _reason_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        reason = str(row.get("rbf_online_reason", "")).strip() or "missing"
        counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


def _v_s_values(rows: list[dict]) -> np.ndarray:
    values = np.asarray(
        [_parse_float_or_nan(row.get("rbf_online_V_s")) for row in rows],
        dtype=np.float64,
    )
    return values[np.isfinite(values)]


def _delta_summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 2:
        summary = _finite_summary([])
        summary["decrease_ratio"] = None
        return summary
    deltas = np.diff(values)
    summary = _finite_summary(deltas)
    summary["decrease_ratio"] = float(np.mean(deltas < 0.0))
    return summary


def _next_after_update_delta_summary(rows: list[dict]) -> dict:
    deltas = []
    for idx in range(len(rows) - 1):
        if not _parse_csv_bool(rows[idx].get("rbf_online_update_enabled", 0)):
            continue
        current_v = _parse_float_or_nan(rows[idx].get("rbf_online_V_s"))
        next_v = _parse_float_or_nan(rows[idx + 1].get("rbf_online_V_s"))
        if np.isfinite(current_v) and np.isfinite(next_v):
            deltas.append(next_v - current_v)
    summary = _finite_summary(deltas)
    summary["decrease_ratio"] = None if not deltas else float(np.mean(np.asarray(deltas) < 0.0))
    return summary


def _aggregate_step_delta_summary(rows_by_rollout: list[list[dict]]) -> dict:
    deltas = []
    for rows in rows_by_rollout:
        values = _v_s_values(rows)
        if values.size >= 2:
            deltas.extend(np.diff(values).tolist())
    summary = _finite_summary(deltas)
    summary["decrease_ratio"] = None if not deltas else float(np.mean(np.asarray(deltas) < 0.0))
    return summary


def _aggregate_next_after_update_delta_summary(rows_by_rollout: list[list[dict]]) -> dict:
    deltas = []
    for rows in rows_by_rollout:
        for idx in range(len(rows) - 1):
            if not _parse_csv_bool(rows[idx].get("rbf_online_update_enabled", 0)):
                continue
            current_v = _parse_float_or_nan(rows[idx].get("rbf_online_V_s"))
            next_v = _parse_float_or_nan(rows[idx + 1].get("rbf_online_V_s"))
            if np.isfinite(current_v) and np.isfinite(next_v):
                deltas.append(next_v - current_v)
    summary = _finite_summary(deltas)
    summary["decrease_ratio"] = None if not deltas else float(np.mean(np.asarray(deltas) < 0.0))
    return summary


def _final_minus_initial_summary(rows_by_rollout: list[list[dict]]) -> dict:
    deltas = []
    for rows in rows_by_rollout:
        values = _v_s_values(rows)
        if values.size >= 2:
            deltas.append(float(values[-1] - values[0]))
    summary = _finite_summary(deltas)
    summary["decrease_ratio"] = None if not deltas else float(np.mean(np.asarray(deltas) < 0.0))
    return summary


def compute_rbf_online_effect_summary(*, result_dir: Path, rollout_results: list[dict]) -> dict:
    rows_by_run = paper.read_rows_by_run(paper.candidate_csv_paths(result_dir))
    per_rollout = []
    rows_by_rollout = []
    all_rows = []
    peak_force_values = []
    peak_wrench_values = []

    for result in rollout_results:
        run_ids = list(result.get("new_run_ids", []))
        run_rows = [
            row
            for run_id in run_ids
            for row in rows_by_run.get(str(run_id), [])
        ]
        rows_by_rollout.append(run_rows)
        all_rows.extend(run_rows)
        contact_rows = [
            row for row in run_rows if _parse_csv_bool(row.get("rbf_contact_active", 0))
        ]
        selected_rows = contact_rows if contact_rows else run_rows
        force_norms = np.asarray([_row_world_force_norm(row) for row in selected_rows], dtype=np.float64)
        wrench_norms = np.asarray(
            [_parse_float_or_nan(row.get("wrench_world_norm")) for row in selected_rows],
            dtype=np.float64,
        )
        force_norms = force_norms[np.isfinite(force_norms)]
        wrench_norms = wrench_norms[np.isfinite(wrench_norms)]
        peak_force = None if force_norms.size == 0 else float(np.max(force_norms))
        peak_wrench = None if wrench_norms.size == 0 else float(np.max(wrench_norms))
        if peak_force is not None:
            peak_force_values.append(peak_force)
        if peak_wrench is not None:
            peak_wrench_values.append(peak_wrench)

        online_enabled_rows = [
            row for row in run_rows if _parse_csv_bool(row.get("rbf_online_update_enabled", 0))
        ]
        phi_before = np.asarray(
            [_vector_from_row(row, "rbf_online_phi_pred_before", 18) for row in run_rows],
            dtype=np.float64,
        ) if run_rows else np.zeros((0, 18), dtype=np.float64)
        phi_after = np.asarray(
            [_vector_from_row(row, "rbf_online_phi_pred_after", 18) for row in run_rows],
            dtype=np.float64,
        ) if run_rows else np.zeros((0, 18), dtype=np.float64)
        v_s_values = _v_s_values(run_rows)
        per_rollout.append(
            {
                "eval_idx": int(result.get("eval_idx", len(per_rollout) + 1)),
                "run_ids": run_ids,
                "num_rows": int(len(run_rows)),
                "num_contact_rows": int(len(contact_rows)),
                "num_online_update_rows": int(len(online_enabled_rows)),
                "reason_counts": _reason_counts(run_rows),
                "peak_contact_force_norm_world": peak_force,
                "peak_wrench_norm_world": peak_wrench,
                "eta": _finite_summary(
                    [_parse_float_or_nan(row.get("rbf_online_eta")) for row in run_rows]
                ),
                "delta_W_norm": _finite_summary(
                    [_parse_float_or_nan(row.get("rbf_online_delta_W_norm")) for row in run_rows]
                ),
                "norm_s": _finite_summary(
                    [_parse_float_or_nan(row.get("rbf_online_norm_s")) for row in run_rows]
                ),
                "V_s": _finite_summary(v_s_values),
                "V_s_step_delta": _delta_summary(v_s_values),
                "V_s_next_after_update_delta": _next_after_update_delta_summary(run_rows),
                "norm_force_excess": _finite_summary(
                    [_parse_float_or_nan(row.get("rbf_online_norm_force_excess")) for row in run_rows]
                ),
                "kd_force_decay_gate": _finite_summary(
                    [_parse_float_or_nan(row.get("rbf_kd_force_decay_gate")) for row in run_rows]
                ),
                "kd_force_decay_target": _finite_summary(
                    [_parse_float_or_nan(row.get("rbf_kd_force_decay_target")) for row in run_rows]
                ),
                "kd_force_decay_force_norm_bar": _finite_summary(
                    [
                        _parse_float_or_nan(row.get("rbf_kd_force_decay_force_norm_bar"))
                        for row in run_rows
                    ]
                ),
                "phi_before_abs_max_by_group": _phi_abs_max_by_group(phi_before),
                "phi_after_abs_max_by_group": _phi_abs_max_by_group(phi_after),
            }
        )

    if all_rows:
        phi_before_all = np.asarray(
            [_vector_from_row(row, "rbf_online_phi_pred_before", 18) for row in all_rows],
            dtype=np.float64,
        )
        phi_after_all = np.asarray(
            [_vector_from_row(row, "rbf_online_phi_pred_after", 18) for row in all_rows],
            dtype=np.float64,
        )
    else:
        phi_before_all = np.zeros((0, 18), dtype=np.float64)
        phi_after_all = np.zeros((0, 18), dtype=np.float64)
    v_s_all = _v_s_values(all_rows)

    return {
        "definition": (
            "This summary is computed from the per-step RBF CSV. "
            "phi_before is the RBF output used by the current control step; "
            "phi_after is the output after the online W update at the same feature. "
            "V_s = 0.5 * s^T M_diag s, where s = e_dot + Lambda_e e. "
            "V_s_next_after_update_delta compares the next logged step against an online-update step."
        ),
        "num_rows": int(len(all_rows)),
        "num_contact_rows": int(
            sum(1 for row in all_rows if _parse_csv_bool(row.get("rbf_contact_active", 0)))
        ),
        "num_online_update_rows": int(
            sum(1 for row in all_rows if _parse_csv_bool(row.get("rbf_online_update_enabled", 0)))
        ),
        "reason_counts": _reason_counts(all_rows),
        "peak_contact_force_norm_world": _finite_summary(peak_force_values),
        "peak_wrench_norm_world": _finite_summary(peak_wrench_values),
        "eta": _finite_summary([_parse_float_or_nan(row.get("rbf_online_eta")) for row in all_rows]),
        "delta_W_norm": _finite_summary(
            [_parse_float_or_nan(row.get("rbf_online_delta_W_norm")) for row in all_rows]
        ),
        "norm_s": _finite_summary([_parse_float_or_nan(row.get("rbf_online_norm_s")) for row in all_rows]),
        "V_s": _finite_summary(v_s_all),
        "V_s_step_delta": _aggregate_step_delta_summary(rows_by_rollout),
        "V_s_next_after_update_delta": _aggregate_next_after_update_delta_summary(rows_by_rollout),
        "V_s_final_minus_initial_by_rollout": _final_minus_initial_summary(rows_by_rollout),
        "norm_force_excess": _finite_summary(
            [_parse_float_or_nan(row.get("rbf_online_norm_force_excess")) for row in all_rows]
        ),
        "kd_force_decay_gate": _finite_summary(
            [_parse_float_or_nan(row.get("rbf_kd_force_decay_gate")) for row in all_rows]
        ),
        "kd_force_decay_target": _finite_summary(
            [_parse_float_or_nan(row.get("rbf_kd_force_decay_target")) for row in all_rows]
        ),
        "kd_force_decay_force_norm_bar": _finite_summary(
            [
                _parse_float_or_nan(row.get("rbf_kd_force_decay_force_norm_bar"))
                for row in all_rows
            ]
        ),
        "phi_before_abs_max_by_group": _phi_abs_max_by_group(phi_before_all),
        "phi_after_abs_max_by_group": _phi_abs_max_by_group(phi_after_all),
        "per_rollout": per_rollout,
    }


def _phi_abs_max_by_group(phi_matrix: np.ndarray) -> dict:
    phi_matrix = np.asarray(phi_matrix, dtype=np.float64)
    if phi_matrix.size == 0:
        return {
            "dxd": [0.0] * 6,
            "K": [0.0] * 6,
            "D": [0.0] * 6,
            "dxd_max": 0.0,
            "K_max": 0.0,
            "D_max": 0.0,
        }
    phi_matrix = phi_matrix.reshape(-1, 18)
    abs_max = np.nanmax(np.abs(phi_matrix), axis=0)
    abs_max = np.where(np.isfinite(abs_max), abs_max, 0.0)
    return {
        "dxd": abs_max[:6].tolist(),
        "K": abs_max[6:12].tolist(),
        "D": abs_max[12:18].tolist(),
        "dxd_max": float(np.max(abs_max[:6])),
        "K_max": float(np.max(abs_max[6:12])),
        "D_max": float(np.max(abs_max[12:18])),
    }


def main():
    args = parse_args()
    resolve_paths(args)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    args.auto_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("rbf_online_%Y%m%d_%H%M%S")
    run_dir = args.auto_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    rbf_config_path = resolve_rbf_config_path(args)
    _, loaded_rbf = paper.load_rbf_config(rbf_config_path)
    rbf_config = prepare_rbf_config_for_online(loaded_rbf, args)
    env_config = build_env_config(args, rbf_config)
    update_params = make_online_params(args)

    env = None
    policy = None
    rollout = paper.load_rollout_demo()
    install_online_csv_logger(rollout, feature_dim=_rbf_feature_dim(args))
    nominal_vise_pose_w = np.asarray(env_config["vise_pose_w"], dtype=np.float64).reshape(7)
    current_weights = np.asarray(rbf_config["weights"], dtype=np.float64).reshape(-1, 18)
    W0 = current_weights.copy()

    atomic_write_json(
        run_dir / "rbf_online_config.json",
        {
            "run_id": run_id,
            "started_at": paper.now_string(),
            "actor_path": str(args.actor_path),
            "policy_arch": args.policy_arch,
            "policy_history_len": _policy_history_len(args),
            "rbf_config_path": str(rbf_config_path),
            "parameter_names": ONLINE_PARAMETER_NAMES,
            "feature_mode": _rbf_feature_mode(args),
            "feature_dim": _rbf_feature_dim(args),
            "force_only_input": _rbf_force_only_input(args),
            "feature_window_size": RBF_FEATURE_WINDOW_SIZE,
            "feature_sample_period_sec": RBF_FEATURE_SAMPLE_PERIOD_SEC,
            "residual_update_period_sec": RBF_RESIDUAL_UPDATE_PERIOD_SEC,
            "min_contact_age_for_rbf_sec": RBF_MIN_CONTACT_AGE_SEC,
            "num_evals": int(args.num_evals),
            "enable_rbf_online_update": bool(args.enable_rbf_online_update),
            "vise_pose_xy_randomization": {
                "radius_min": float(args.vise_pose_xy_random_radius_min),
                "radius_max": float(args.vise_pose_xy_random_radius),
                "sampling": "uniform_annulus_area",
            },
            "online_update_params": {
                "lambda_e": update_params.lambda_e.tolist(),
                "f_safe_bar": update_params.f_safe_bar.tolist(),
                "eta0": update_params.eta0,
                "eta_min": update_params.eta_min,
                "eta_max": update_params.eta_max,
                "sigma": update_params.sigma,
                "delta_W_max": float(args.delta_W_max),
                "enable_dxd_update": bool(update_params.enable_dxd_update),
                "alpha_xdot": float(update_params.alpha_xdot),
                "alpha_K": float(update_params.alpha_K),
                "alpha_D": float(update_params.alpha_D),
                "output_safety_mode": update_params.output_safety_mode,
                "enable_kd_force_decay": bool(update_params.enable_kd_force_decay),
                "kd_force_decay_low_bar": float(update_params.kd_force_decay_low_bar),
                "kd_force_decay_high_bar": float(update_params.kd_force_decay_high_bar),
                "kd_force_decay_tau_min_sec": float(
                    update_params.kd_force_decay_tau_min_sec
                ),
                "kd_force_decay_tau_max_sec": float(
                    update_params.kd_force_decay_tau_max_sec
                ),
                "kd_force_decay_attack_tau_sec": float(
                    update_params.kd_force_decay_attack_tau_sec
                ),
            },
        },
    )

    try:
        if not args.dry_run:
            env = rollout.RLEnv_Rbf_Comp(rollout.get_data_path, config=env_config)
            W0 = install_online_weight_update(env, update_params)
            current_weights = W0.copy()
            validate_online_runtime_dimensions(env=env, rbf_config=rbf_config, args=args)
            policy = _build_policy_from_env(env, args, rollout)

        print("RBF online adaptive W demo")
        print(f"run_dir={run_dir}")
        print(f"actor_path={args.actor_path}")
        print(f"policy_arch={args.policy_arch}")
        print(f"rbf_config_path={rbf_config_path}")
        print(f"rbf_correction={bool(args.enable_rbf_correction)}")
        print(f"online_update={bool(args.enable_rbf_online_update)}")
        print(
            "kd_force_decay="
            f"{bool(update_params.enable_kd_force_decay)} | "
            f"force_bar=[{float(update_params.kd_force_decay_low_bar):.3f}, "
            f"{float(update_params.kd_force_decay_high_bar):.3f}] | "
            f"tau_release=[{float(update_params.kd_force_decay_tau_min_sec):.3f}, "
            f"{float(update_params.kd_force_decay_tau_max_sec):.3f}] | "
            f"tau_attack={float(update_params.kd_force_decay_attack_tau_sec):.3f}"
        )
        print(
            "vise_pose_xy_random_radius="
            f"[{float(args.vise_pose_xy_random_radius_min):.6f}, "
            f"{float(args.vise_pose_xy_random_radius):.6f}]"
        )
        print(f"num_evals={args.num_evals}")

        rollout_results = []
        rng = np.random.default_rng(int(args.random_seed))
        for eval_idx in range(1, int(args.num_evals) + 1):
            reset_pose = paper.sample_pre_rl_random_pose(rng)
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
                f"[rbf-online eval {eval_idx}/{int(args.num_evals)}] "
                f"vise_xy=({vise_pose_list[0]:.6f}, {vise_pose_list[1]:.6f}) | "
                f"offset=({vise_xy_offset[0]:+.6f}, {vise_xy_offset[1]:+.6f})"
            )
            try:
                result = paper.evaluate_candidate_in_process(
                    args=args,
                    env=env,
                    policy=policy,
                    candidate_dir=run_dir,
                    label=run_id,
                    eval_idx=eval_idx,
                    reset_pose=reset_pose,
                    weights=current_weights,
                )
            except Exception as exc:  # noqa: BLE001
                if not args.keep_going_on_rollout_failure:
                    raise
                result = {
                    "label": run_id,
                    "eval_idx": int(eval_idx),
                    "success": False,
                    "objective_score": float(args.failure_objective),
                    "objective_source": "rollout_exception",
                    "new_run_ids": [],
                    "error": repr(exc),
                }
                print(f"[rbf-online eval {eval_idx}] failed: {result['error']}")
            rollout_results.append(result)
            if env is not None:
                current_weights = np.asarray(env.rbf_admittance_compensator.weights, dtype=np.float64).reshape(-1, 18)
            print(
                f"[rbf-online eval {eval_idx}/{int(args.num_evals)}] done | "
                f"success={int(bool(result.get('success', False)))} | "
                f"J={paper.format_objective(result.get('objective_score'))} | "
                f"reason={paper.describe_sample_stop_reason(result)} | "
                f"source={result.get('objective_source', '')}"
            )

        objective_scores = [
            float(item["objective_score"])
            for item in rollout_results
            if np.isfinite(float(item.get("objective_score", np.nan)))
        ]
        objective_mean = None if not objective_scores else float(np.mean(objective_scores))
        success_rate = float(np.mean([bool(item.get("success", False)) for item in rollout_results]))
        failure_reasons = paper.summarize_failure_reasons(rollout_results)
        rbf_effect_summary = compute_rbf_online_effect_summary(
            result_dir=run_dir,
            rollout_results=rollout_results,
        )
        details_path = run_dir / "rbf_online_results.json"
        final_weight_path = run_dir / "rbf_weight_online_final.json"
        atomic_write_json(
            final_weight_path,
            {
                "rbf_admittance_compensation": {
                    **rbf_config,
                    "weights": current_weights.tolist(),
                },
                "metadata": {
                    "generated_by": "demo/demo_auto_run_rbf_online.py",
                    "generated_at": paper.now_string(),
                    "source_rbf_config_path": str(rbf_config_path),
                    "initial_weight_norm": float(np.linalg.norm(W0)),
                    "final_weight_norm": float(np.linalg.norm(current_weights)),
                    "delta_weight_norm": float(np.linalg.norm(current_weights - W0)),
                    "rbf_effect_summary_path": str(details_path),
                },
            },
        )
        atomic_write_json(
            details_path,
            {
                "run_id": run_id,
                "objective_mean": objective_mean,
                "success_rate": success_rate,
                "failure_reasons": failure_reasons,
                "final_weight_path": str(final_weight_path),
                "initial_weight_norm": float(np.linalg.norm(W0)),
                "final_weight_norm": float(np.linalg.norm(current_weights)),
                "delta_weight_norm": float(np.linalg.norm(current_weights - W0)),
                "rbf_effect_summary": rbf_effect_summary,
                "rollouts": rollout_results,
            },
        )
        force_summary = rbf_effect_summary["peak_contact_force_norm_world"]
        phi_after_group = rbf_effect_summary["phi_after_abs_max_by_group"]
        V_summary = rbf_effect_summary["V_s"]
        V_update_delta = rbf_effect_summary["V_s_next_after_update_delta"]
        append_summary_row(
            args.summary_log_path,
            {
                "run_id": run_id,
                "started_at": paper.now_string(),
                "num_evals": int(args.num_evals),
                "objective_mean": paper.format_objective(objective_mean),
                "success_rate": f"{success_rate:.3f}",
                "peak_contact_force_mean": paper.format_objective(force_summary["mean"]),
                "peak_contact_force_max": paper.format_objective(force_summary["max"]),
                "online_updates": int(rbf_effect_summary["num_online_update_rows"]),
                "online_projected_steps": int(
                    rbf_effect_summary["reason_counts"].get("projected_output_clip", 0)
                ),
                "online_delta_weight_norm": paper.format_objective(
                    float(np.linalg.norm(current_weights - W0))
                ),
                "V_s_mean": paper.format_objective(V_summary["mean"]),
                "V_s_next_after_update_delta_mean": paper.format_objective(
                    V_update_delta["mean"]
                ),
                "V_s_next_after_update_decrease_ratio": (
                    ""
                    if V_update_delta["decrease_ratio"] is None
                    else f"{float(V_update_delta['decrease_ratio']):.3f}"
                ),
                "max_abs_phi_K": paper.format_objective(phi_after_group["K_max"]),
                "max_abs_phi_D": paper.format_objective(phi_after_group["D_max"]),
                "failure_reasons": failure_reasons,
                "details_path": str(details_path),
            },
        )
        atomic_write_json(
            args.state_path,
            {
                "updated_at": paper.now_string(),
                "status": "stopped",
                "run_id": run_id,
                "objective_mean": objective_mean,
                "success_rate": success_rate,
                "failure_reasons": failure_reasons,
                "rbf_effect_summary": {
                    "peak_contact_force_norm_world": force_summary,
                    "num_online_update_rows": int(rbf_effect_summary["num_online_update_rows"]),
                    "reason_counts": rbf_effect_summary["reason_counts"],
                    "phi_after_abs_max_by_group": phi_after_group,
                    "V_s": V_summary,
                    "V_s_next_after_update_delta": V_update_delta,
                    "delta_weight_norm": float(np.linalg.norm(current_weights - W0)),
                },
                "details_path": str(details_path),
                "final_weight_path": str(final_weight_path),
            },
        )
        print(
            f"rbf-online done | J={paper.format_objective(objective_mean)} | "
            f"success_rate={success_rate:.3f} | failures={failure_reasons or 'none'}"
        )
        print(
            "rbf-online effect | "
            f"updates={int(rbf_effect_summary['num_online_update_rows'])} | "
            f"reasons={rbf_effect_summary['reason_counts']} | "
            f"delta_W={paper.format_objective(float(np.linalg.norm(current_weights - W0)))} | "
            f"max_phi_K={paper.format_objective(phi_after_group['K_max'])} | "
            f"max_phi_D={paper.format_objective(phi_after_group['D_max'])}"
        )
        print(
            "peak_contact_force_norm_world | "
            f"mean={paper.format_objective(force_summary['mean'])} | "
            f"max={paper.format_objective(force_summary['max'])} | "
            f"min={paper.format_objective(force_summary['min'])} | "
            f"std={paper.format_objective(force_summary['std'])} | "
            f"count={int(force_summary['count'])}"
        )
        print(
            "rbf-online V_s | "
            f"mean={paper.format_objective(V_summary['mean'])} | "
            f"next_update_delta_mean={paper.format_objective(V_update_delta['mean'])} | "
            f"next_update_decrease_ratio={paper.format_objective(V_update_delta['decrease_ratio'])}"
        )
        print(f"details={details_path}")
        print(f"final_weights={final_weight_path}")
    except Exception as exc:  # noqa: BLE001
        error_path = run_dir / "rbf_online_error.json"
        atomic_write_json(
            error_path,
            {
                "updated_at": paper.now_string(),
                "status": "error",
                "run_id": run_id,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        print(f"rbf-online fatal error: {repr(exc)}")
        print(f"error_details={error_path}")
        raise
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
