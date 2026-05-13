import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from old_method.tools.rbf_weight_fitting_common import (  # noqa: E402
    build_matrix,
    build_output_payload,
    compute_psi_matrix,
    ensure_rbf_arrays,
    load_rbf_payload,
)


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

FEATURE_MODE_5X12D = "windowed_wrench_velocity_error_5x12d"
FEATURE_MODE_5X6D = "windowed_wrench_only_5x6d"

DEFAULT_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_online_1"
DEFAULT_CSV_PATH = DEFAULT_RESULT_DIR / "rbf_input_samples_shadow.csv"
DEFAULT_RBF_CONFIG_PATH = DEFAULT_RESULT_DIR / "rbf_cluster_config.json"
DEFAULT_OUTPUT_PATH = DEFAULT_RESULT_DIR / "rbf_weight_init_supervised.json"

DEFAULT_LAMBDA_E = [5.0, 5.0, 5.0, 2.0, 2.0, 2.0]
DEFAULT_F_SAFE_BAR = [0.2] * 6
DEFAULT_S_DEAD = 0.02
DEFAULT_F_DEAD = 0.02
DEFAULT_ETA0 = 2.0e-4
DEFAULT_ETA_MIN = 0.0
DEFAULT_ETA_MAX = 2.0e-3
DEFAULT_C_S = 1.0
DEFAULT_C_F = 1.0
DEFAULT_ADAPTIVE_EPS = 1.0e-9
DEFAULT_LEAK_SIGMA = 1.0e-4
DEFAULT_DELTA_W_MAX = 1.0e-3
DEFAULT_DELTA_XDOT_MAX = [0.010, 0.010, 0.005, 0.10, 0.10, 0.10]
DEFAULT_DELTA_K_MIN = [-30.0] * 6
DEFAULT_DELTA_K_MAX = [30.0] * 6
DEFAULT_DELTA_D_MIN = [-80.0] * 6
DEFAULT_DELTA_D_MAX = [80.0] * 6
DEFAULT_OUTPUT_SAFETY_MODE = "clip_output"
DEFAULT_M_DIAG = [5.0] * 6
DEFAULT_ENABLE_DXD_UPDATE = False
DEFAULT_ALPHA_XDOT = 1.0
DEFAULT_ALPHA_K = 10000.0
DEFAULT_ALPHA_D = 20000.0


@dataclass
class OnlineReplayParams:
    enabled: bool
    lambda_e: np.ndarray
    f_safe_bar: np.ndarray
    s_dead: float
    f_dead: float
    eta0: float
    eta_min: float
    eta_max: float
    c_s: float
    c_f: float
    eps: float
    sigma: float
    delta_W_max: float | np.ndarray
    delta_xdot_max: np.ndarray
    delta_K_min: np.ndarray
    delta_K_max: np.ndarray
    delta_D_min: np.ndarray
    delta_D_max: np.ndarray
    output_safety_mode: str
    enable_dxd_update: bool
    alpha_xdot: float
    alpha_K: float
    alpha_D: float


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


def update_rbf_weight_online_replay(
    W,
    W0,
    psi,
    F_ext_bar,
    e,
    e_dot,
    M_diag,
    contact_active,
    params: OnlineReplayParams,
):
    W = np.asarray(W, dtype=np.float64)
    W0 = np.asarray(W0, dtype=np.float64)
    if W.ndim != 2 or W.shape[1] != 18:
        raise ValueError(f"`W` must have shape (N_basis, 18), got {W.shape}.")
    if W0.shape != W.shape:
        raise ValueError(f"`W0` must have shape {W.shape}, got {W0.shape}.")
    psi = np.asarray(psi, dtype=np.float64).reshape(-1)
    if psi.size != W.shape[0]:
        raise ValueError(f"`psi` length mismatch: expected {W.shape[0]}, got {psi.size}.")
    F_ext_bar = _vector(F_ext_bar, 6, "F_ext_bar")
    e = _vector(e, 6, "e")
    e_dot = _vector(e_dot, 6, "e_dot")
    M_diag = _vector(M_diag, 6, "M_diag", positive=True)

    phi_pred_before = W.T @ psi
    force_excess = np.maximum(np.abs(F_ext_bar) - params.f_safe_bar, 0.0)
    s = e_dot + params.lambda_e * e
    norm_s = float(np.linalg.norm(s))
    norm_force_excess = float(np.linalg.norm(force_excess))
    psi_norm_sq = float(np.dot(psi, psi))

    if not bool(params.enabled):
        return W.copy(), {
            "reason": "disabled",
            "update_enabled": False,
            "eta": 0.0,
            "norm_s": norm_s,
            "norm_force_excess": norm_force_excess,
            "grad_norm": 0.0,
            "delta_W_norm": 0.0,
            "phi_pred_before": phi_pred_before,
            "phi_pred_after": phi_pred_before,
        }
    if not bool(contact_active):
        return W.copy(), {
            "reason": "inactive_contact",
            "update_enabled": False,
            "eta": 0.0,
            "norm_s": norm_s,
            "norm_force_excess": norm_force_excess,
            "grad_norm": 0.0,
            "delta_W_norm": 0.0,
            "phi_pred_before": phi_pred_before,
            "phi_pred_after": phi_pred_before,
        }
    if norm_s < float(params.s_dead) and norm_force_excess < float(params.f_dead):
        return W.copy(), {
            "reason": "dead_zone",
            "update_enabled": False,
            "eta": 0.0,
            "norm_s": norm_s,
            "norm_force_excess": norm_force_excess,
            "grad_norm": 0.0,
            "delta_W_norm": 0.0,
            "phi_pred_before": phi_pred_before,
            "phi_pred_after": phi_pred_before,
        }

    g_xdot = float(params.alpha_xdot) * (-s)
    g_K = float(params.alpha_K) * (-(e * s) / M_diag)
    g_D = float(params.alpha_D) * (-(e_dot * s) / M_diag)
    if not bool(params.enable_dxd_update):
        g_xdot = np.zeros(6, dtype=np.float64)
    g_phi = np.concatenate([g_xdot, g_K, g_D], axis=0)

    grad_error = np.outer(psi, g_phi)
    grad_leak = float(params.sigma) * (W - W0)
    grad = grad_error + grad_leak
    q = 1.0 + float(params.c_s) * norm_s + float(params.c_f) * norm_force_excess
    eta = float(params.eta0) * q / (float(params.eps) + psi_norm_sq)
    eta = float(np.clip(eta, float(params.eta_min), float(params.eta_max)))
    W_candidate = W - eta * grad

    delta_W_max = np.asarray(params.delta_W_max, dtype=np.float64)
    if delta_W_max.ndim == 0 or delta_W_max.size == 1:
        delta_W_max = np.full(W.shape, float(delta_W_max.reshape(-1)[0]))
    else:
        delta_W_max = delta_W_max.reshape(W.shape)
    if np.any(delta_W_max < 0.0) or np.any(~np.isfinite(delta_W_max)):
        raise ValueError("`delta_W_max` must be non-negative and finite.")

    delta_W = np.clip(W_candidate - W, -delta_W_max, delta_W_max)
    W_new = W + delta_W

    phi_min = np.concatenate(
        [-params.delta_xdot_max, params.delta_K_min, params.delta_D_min],
        axis=0,
    )
    phi_max = np.concatenate(
        [params.delta_xdot_max, params.delta_K_max, params.delta_D_max],
        axis=0,
    )
    phi_after = W_new.T @ psi
    reason = "updated"
    safety_mode = str(params.output_safety_mode).strip().lower()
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

    return W_new, {
        "reason": reason,
        "update_enabled": True,
        "eta": eta,
        "norm_s": norm_s,
        "norm_force_excess": norm_force_excess,
        "grad_norm": float(np.linalg.norm(grad)),
        "delta_W_norm": float(np.linalg.norm(delta_W)),
        "phi_pred_before": phi_pred_before,
        "phi_pred_after": phi_after,
    }


def load_csv_rows(csv_path: Path) -> list[dict]:
    with Path(csv_path).open("r", encoding="utf-8", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))
    if not rows:
        raise ValueError(f"No rows found in {csv_path}.")
    rows.sort(key=lambda row: (str(row.get("run_id", "")), int(row.get("step_idx", 0))))
    return rows


def infer_source_feature_dim(rows: list[dict], feature_prefix: str) -> int:
    first = rows[0]
    dim = 0
    while f"{feature_prefix}_{dim}" in first:
        dim += 1
    if dim <= 0:
        raise KeyError(f"No `{feature_prefix}_*` columns found.")
    return dim


def resolve_feature_indices(rbf_payload: dict, source_feature_dim: int) -> np.ndarray:
    metadata = rbf_payload.get("metadata", {})
    raw_indices = metadata.get("feature_source_indices")
    if raw_indices is None:
        raw_indices = rbf_payload.get("feature_source_indices")
    if raw_indices is not None:
        indices = np.asarray(raw_indices, dtype=np.int64).reshape(-1)
        if indices.size != np.asarray(rbf_payload["centers"]).shape[1]:
            raise ValueError("`feature_source_indices` length does not match center dimension.")
        return indices

    centers = np.asarray(rbf_payload["centers"], dtype=np.float64)
    feature_dim = int(centers.shape[1])
    if feature_dim == int(source_feature_dim):
        return np.arange(feature_dim, dtype=np.int64)
    if feature_dim == 30 and int(source_feature_dim) == 60:
        indices = []
        for frame_idx in range(5):
            base = frame_idx * 12
            indices.extend(range(base, base + 6))
        return np.asarray(indices, dtype=np.int64)
    raise ValueError(
        "Cannot infer feature extraction indices: "
        f"source_feature_dim={source_feature_dim}, config_feature_dim={feature_dim}."
    )


def build_feature_matrix_from_rows(
    rows: list[dict],
    *,
    feature_prefix: str,
    source_feature_dim: int,
    feature_indices: np.ndarray,
    feature_scales: np.ndarray,
) -> np.ndarray:
    source = build_matrix(rows, feature_prefix, int(source_feature_dim))
    feature_indices = np.asarray(feature_indices, dtype=np.int64).reshape(-1)
    raw_features = source[:, feature_indices]
    feature_scales = np.asarray(feature_scales, dtype=np.float64).reshape(-1)
    if feature_scales.size != raw_features.shape[1]:
        raise ValueError(
            f"`feature_scales` length {feature_scales.size} does not match "
            f"feature dim {raw_features.shape[1]}."
        )
    return raw_features / np.maximum(feature_scales[None, :], 1e-9)


def latest_force_bar_from_feature(z_bar: np.ndarray, *, feature_mode: str) -> np.ndarray:
    z_bar = np.asarray(z_bar, dtype=np.float64).reshape(-1)
    feature_mode = str(feature_mode)
    if feature_mode == FEATURE_MODE_5X6D or z_bar.size == 30:
        return z_bar[-6:]
    if feature_mode == FEATURE_MODE_5X12D or z_bar.size == 60:
        return z_bar[-12:-6]
    if z_bar.size >= 6:
        return z_bar[-6:]
    raise ValueError(f"Cannot extract F_ext_bar from feature length {z_bar.size}.")


def row_bool(row: dict, key: str, default: bool = False) -> bool:
    raw = row.get(key)
    if raw is None:
        return bool(default)
    try:
        return int(raw) != 0
    except (TypeError, ValueError):
        return str(raw).strip().lower() in {"true", "yes", "on"}


def finite_stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
        "std": float(np.std(arr)),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fit the initial online RBF W by replaying direct-RL CSV samples through "
            "the same adaptive W update law used by demo_auto_run_rbf_online.py."
        )
    )
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--rbf-config-path", type=Path, default=DEFAULT_RBF_CONFIG_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--feature-prefix", type=str, default="rbf_feature_z_raw")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--w0-mode",
        type=str,
        default="zeros",
        choices=["zeros", "config"],
        help="Leak reference W0. `zeros` gives a clean online-replay initializer.",
    )
    parser.add_argument(
        "--start-W-mode",
        type=str,
        default="w0",
        choices=["zeros", "config", "w0"],
        help="Initial W before replay. Usually keep this as w0.",
    )
    parser.add_argument("--state-error-prefix", type=str, default="controller_state_error_w")
    parser.add_argument("--velocity-error-prefix", type=str, default="rbf_velocity_error_local")
    parser.add_argument("--M-diag", nargs="+", type=float, default=DEFAULT_M_DIAG)
    parser.add_argument("--lambda-e", nargs="+", type=float, default=DEFAULT_LAMBDA_E)
    parser.add_argument("--f-safe-bar", nargs="+", type=float, default=DEFAULT_F_SAFE_BAR)
    parser.add_argument("--s-dead", type=float, default=DEFAULT_S_DEAD)
    parser.add_argument("--f-dead", type=float, default=DEFAULT_F_DEAD)
    parser.add_argument("--eta0", type=float, default=DEFAULT_ETA0)
    parser.add_argument("--eta-min", type=float, default=DEFAULT_ETA_MIN)
    parser.add_argument("--eta-max", type=float, default=DEFAULT_ETA_MAX)
    parser.add_argument("--c-s", type=float, default=DEFAULT_C_S)
    parser.add_argument("--c-f", type=float, default=DEFAULT_C_F)
    parser.add_argument("--adaptive-eps", type=float, default=DEFAULT_ADAPTIVE_EPS)
    parser.add_argument("--leak-sigma", type=float, default=DEFAULT_LEAK_SIGMA)
    parser.add_argument("--delta-W-max", type=float, default=DEFAULT_DELTA_W_MAX)
    parser.add_argument("--delta-xdot-max", nargs="+", type=float, default=DEFAULT_DELTA_XDOT_MAX)
    parser.add_argument("--delta-K-min", nargs="+", type=float, default=DEFAULT_DELTA_K_MIN)
    parser.add_argument("--delta-K-max", nargs="+", type=float, default=DEFAULT_DELTA_K_MAX)
    parser.add_argument("--delta-D-min", nargs="+", type=float, default=DEFAULT_DELTA_D_MIN)
    parser.add_argument("--delta-D-max", nargs="+", type=float, default=DEFAULT_DELTA_D_MAX)
    parser.add_argument(
        "--output-safety-mode",
        type=str,
        default=DEFAULT_OUTPUT_SAFETY_MODE,
        choices=["rollback", "clip_output"],
    )
    parser.add_argument(
        "--enable-dxd-update",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_DXD_UPDATE,
        help="Allow replay to update the first 6 dxd residual columns. Disabled by default for K/D-only init.",
    )
    parser.add_argument(
        "--alpha-xdot",
        type=float,
        default=DEFAULT_ALPHA_XDOT,
        help="Gradient scale for dxd residual columns. Ignored when --no-enable-dxd-update.",
    )
    parser.add_argument(
        "--alpha-K",
        type=float,
        default=DEFAULT_ALPHA_K,
        help="Gradient scale for K residual columns.",
    )
    parser.add_argument(
        "--alpha-D",
        type=float,
        default=DEFAULT_ALPHA_D,
        help="Gradient scale for D residual columns.",
    )
    parser.add_argument(
        "--skip-zero-feature",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip rows whose normalized RBF feature is essentially zero.",
    )
    return parser.parse_args()


def make_params(args) -> OnlineReplayParams:
    return OnlineReplayParams(
        enabled=True,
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
    )


def select_reference_weights(rbf_payload: dict, mode: str) -> np.ndarray:
    config_weights = np.asarray(rbf_payload["weights"], dtype=np.float64)
    mode = str(mode)
    if mode == "zeros":
        return np.zeros_like(config_weights)
    if mode == "config":
        return config_weights.copy()
    raise ValueError(f"Unsupported W mode {mode!r}.")


def main():
    args = parse_args()
    if int(args.epochs) <= 0:
        raise ValueError("`epochs` must be positive.")

    rows = load_csv_rows(args.csv_path)
    source_payload, raw_rbf_payload = load_rbf_payload(args.rbf_config_path)
    rbf_payload = ensure_rbf_arrays(raw_rbf_payload)
    if list(rbf_payload["parameter_names"]) != list(ONLINE_PARAMETER_NAMES):
        raise ValueError(
            "Online replay expects parameter_names in [dxd, K, D] order. "
            f"Got {list(rbf_payload['parameter_names'])}."
        )

    centers = np.asarray(rbf_payload["centers"], dtype=np.float64)
    widths = np.asarray(rbf_payload["widths"], dtype=np.float64)
    feature_scales = np.asarray(
        rbf_payload.get("feature_scales", np.ones(centers.shape[1])),
        dtype=np.float64,
    ).reshape(-1)
    source_feature_dim = infer_source_feature_dim(rows, args.feature_prefix)
    feature_indices = resolve_feature_indices(
        {**rbf_payload, "metadata": source_payload.get("metadata", {})},
        source_feature_dim,
    )
    feature_matrix = build_feature_matrix_from_rows(
        rows,
        feature_prefix=args.feature_prefix,
        source_feature_dim=source_feature_dim,
        feature_indices=feature_indices,
        feature_scales=feature_scales,
    )
    psi_matrix = compute_psi_matrix(
        feature_matrix,
        centers,
        widths,
        normalize_basis=bool(rbf_payload.get("normalize_basis", True)),
    )
    e_matrix = build_matrix(rows, args.state_error_prefix, 6)
    e_dot_matrix = build_matrix(rows, args.velocity_error_prefix, 6)
    M_diag = _vector(args.M_diag, 6, "M_diag", positive=True)
    params = make_params(args)
    feature_mode = str(
        rbf_payload.get(
            "feature_mode",
            FEATURE_MODE_5X6D if centers.shape[1] == 30 else FEATURE_MODE_5X12D,
        )
    )

    W0 = select_reference_weights(rbf_payload, args.w0_mode)
    if args.start_W_mode == "w0":
        W = W0.copy()
    else:
        W = select_reference_weights(rbf_payload, args.start_W_mode)

    total_attempted = 0
    total_updated = 0
    reason_counts: dict[str, int] = {}
    eta_values = []
    delta_values = []
    norm_s_values = []
    norm_f_values = []

    for epoch_idx in range(1, int(args.epochs) + 1):
        epoch_attempted = 0
        epoch_updated = 0
        for row_idx, row in enumerate(rows):
            z_bar = feature_matrix[row_idx]
            if bool(args.skip_zero_feature) and float(np.linalg.norm(z_bar)) <= 1e-12:
                contact_active = False
            else:
                contact_active = row_bool(row, "rbf_contact_active", False)
            F_ext_bar = latest_force_bar_from_feature(z_bar, feature_mode=feature_mode)
            W, debug = update_rbf_weight_online_replay(
                W,
                W0,
                psi_matrix[row_idx],
                F_ext_bar,
                e_matrix[row_idx],
                e_dot_matrix[row_idx],
                M_diag,
                contact_active,
                params,
            )
            total_attempted += 1
            epoch_attempted += 1
            reason = str(debug["reason"])
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            eta_values.append(float(debug["eta"]))
            delta_values.append(float(debug["delta_W_norm"]))
            norm_s_values.append(float(debug["norm_s"]))
            norm_f_values.append(float(debug["norm_force_excess"]))
            if bool(debug["update_enabled"]) and float(debug["delta_W_norm"]) > 0.0:
                total_updated += 1
                epoch_updated += 1
        print(
            f"[epoch {epoch_idx}/{int(args.epochs)}] "
            f"rows={epoch_attempted} | updated={epoch_updated} | "
            f"W_norm={float(np.linalg.norm(W)):.6f}"
        )

    phi_matrix = psi_matrix @ W
    if not bool(params.enable_dxd_update):
        W[:, :6] = 0.0
        phi_matrix = psi_matrix @ W
    phi_abs_max = np.max(np.abs(phi_matrix), axis=0)
    fit_debug = {
        "rows_total": int(len(rows)),
        "epochs": int(args.epochs),
        "updates_attempted": int(total_attempted),
        "updates_applied": int(total_updated),
        "reason_counts": reason_counts,
        "eta": finite_stats(eta_values),
        "delta_W_norm": finite_stats(delta_values),
        "norm_s": finite_stats(norm_s_values),
        "norm_force_excess": finite_stats(norm_f_values),
        "W_l2_norm": float(np.linalg.norm(W)),
        "delta_W_from_W0_l2_norm": float(np.linalg.norm(W - W0)),
        "phi_abs_max": phi_abs_max.tolist(),
        "feature_source_indices": [int(idx) for idx in feature_indices.tolist()],
        "feature_dim": int(centers.shape[1]),
        "source_feature_dim": int(source_feature_dim),
        "feature_mode": feature_mode,
        "state_error_prefix": str(args.state_error_prefix),
        "velocity_error_prefix": str(args.velocity_error_prefix),
    }
    metadata_updates = {
        "generated_by": "tools/fit_rbf_init_online_replay.py",
        "fit_version": "online_adaptive_replay",
        "source_csv": str(args.csv_path),
        "source_rbf_config": str(args.rbf_config_path),
        "parameter_names": list(rbf_payload["parameter_names"]),
        "w0_mode": str(args.w0_mode),
        "start_W_mode": str(args.start_W_mode),
        "online_replay_params": {
            "lambda_e": params.lambda_e.tolist(),
            "f_safe_bar": params.f_safe_bar.tolist(),
            "s_dead": float(params.s_dead),
            "f_dead": float(params.f_dead),
            "eta0": float(params.eta0),
            "eta_min": float(params.eta_min),
            "eta_max": float(params.eta_max),
            "c_s": float(params.c_s),
            "c_f": float(params.c_f),
            "adaptive_eps": float(params.eps),
            "leak_sigma": float(params.sigma),
            "delta_W_max": float(args.delta_W_max),
            "delta_xdot_max": params.delta_xdot_max.tolist(),
            "delta_K_min": params.delta_K_min.tolist(),
            "delta_K_max": params.delta_K_max.tolist(),
            "delta_D_min": params.delta_D_min.tolist(),
            "delta_D_max": params.delta_D_max.tolist(),
            "output_safety_mode": str(params.output_safety_mode),
            "enable_dxd_update": bool(params.enable_dxd_update),
            "alpha_xdot": float(params.alpha_xdot),
            "alpha_K": float(params.alpha_K),
            "alpha_D": float(params.alpha_D),
            "M_diag": M_diag.tolist(),
        },
        "fit_debug": fit_debug,
    }
    output_payload = build_output_payload(
        source_payload=source_payload,
        source_rbf_payload=rbf_payload,
        updated_weights=W,
        metadata_updates=metadata_updates,
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(output_payload, file_obj, indent=2)
        file_obj.write("\n")

    print(f"Wrote online-replay RBF init to {args.output_path}")
    print(f"rows={len(rows)} | epochs={int(args.epochs)} | updates={total_updated}/{total_attempted}")
    print(f"reason_counts={reason_counts}")
    print(f"W_norm={fit_debug['W_l2_norm']:.6f}")
    print(f"delta_W_from_W0_norm={fit_debug['delta_W_from_W0_l2_norm']:.6f}")
    print(f"phi_abs_max={phi_abs_max}")
    print(f"eta_stats={fit_debug['eta']}")
    print(f"delta_W_norm_stats={fit_debug['delta_W_norm']}")


if __name__ == "__main__":
    main()
