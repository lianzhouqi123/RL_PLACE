import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RBF_ALL_PARAMETER_NAMES = [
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
RBF_DXD_PARAMETER_NAMES = [
    "dxd_x",
    "dxd_y",
    "dxd_z",
    "dxd_rx",
    "dxd_ry",
    "dxd_rz",
]
RBF_ALL_WITH_DXD_PARAMETER_NAMES = RBF_ALL_PARAMETER_NAMES + RBF_DXD_PARAMETER_NAMES
RBF_CORE_PARAMETER_NAMES = ["kx", "ky", "krz", "dx", "dy", "drz"]

PARAMETER_AXIS_INDEX = {
    "kx": 0,
    "ky": 1,
    "kz": 2,
    "krx": 3,
    "kry": 4,
    "krz": 5,
    "dx": 0,
    "dy": 1,
    "dz": 2,
    "drx": 3,
    "dry": 4,
    "drz": 5,
    "dxd_x": 0,
    "dxd_y": 1,
    "dxd_z": 2,
    "dxd_rx": 3,
    "dxd_ry": 4,
    "dxd_rz": 5,
}

STIFFNESS_PARAMETER_NAMES = {
    "kx",
    "ky",
    "kz",
    "krx",
    "kry",
    "krz",
}

DAMPING_PARAMETER_NAMES = {
    "dx",
    "dy",
    "dz",
    "drx",
    "dry",
    "drz",
}

DXD_PARAMETER_NAMES = set(RBF_DXD_PARAMETER_NAMES)


@dataclass
class HeuristicLabelConfig:
    stiffness_force_gain: float
    stiffness_velocity_gain: float
    damping_contact_gain: float
    damping_velocity_gain: float
    stiffness_delta_clip: float
    damping_delta_clip: float
    sample_weight_contact_gain: float
    sample_weight_velocity_gain: float
    sample_weight_run_gain: float
    run_badness_blend_gain: float


def infer_parameter_interface_name(parameter_names) -> str:
    parameter_names = list(parameter_names)
    if parameter_names == RBF_CORE_PARAMETER_NAMES:
        return "core_6d"
    if parameter_names == RBF_ALL_PARAMETER_NAMES:
        return "full_12d"
    if parameter_names == RBF_ALL_WITH_DXD_PARAMETER_NAMES:
        return "full_18d"
    return f"custom_{len(parameter_names)}d"


def validate_parameter_interface(parameter_names, expected_interface: str) -> None:
    expected_interface = str(expected_interface).strip().lower()
    if expected_interface == "match_input_config":
        return
    parameter_names = list(parameter_names)
    if expected_interface == "core_6d":
        expected_names = RBF_CORE_PARAMETER_NAMES
    elif expected_interface == "full_12d":
        expected_names = RBF_ALL_PARAMETER_NAMES
    elif expected_interface == "full_18d":
        expected_names = RBF_ALL_WITH_DXD_PARAMETER_NAMES
    else:
        raise ValueError(
            "`expected_parameter_interface` must be one of "
            "['match_input_config', 'core_6d', 'full_12d', 'full_18d']."
        )
    if parameter_names != expected_names:
        raise ValueError(
            "Input RBF config parameter_names do not match the expected interface. "
            f"expected {expected_names}, got {parameter_names}."
        )


def add_shared_io_args(parser, *, default_output_path: Path | str, default_csv_path: Path | str, default_rbf_config_path: Path | str, default_feature_prefix: str):
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path(default_csv_path),
        help="CSV file exported by demo_rl_policy_run_rbf_comp.py.",
    )
    parser.add_argument(
        "--rbf-config-path",
        type=Path,
        default=Path(default_rbf_config_path),
        help="RBF config JSON containing centers, widths and parameter_names.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path(default_output_path),
        help="Where to write the updated JSON config.",
    )
    parser.add_argument(
        "--feature-prefix",
        type=str,
        default=str(default_feature_prefix),
        help="CSV column prefix used to reconstruct normalized RBF features.",
    )


def add_gamma_arg(parser, *, default_gamma=None):
    parser.add_argument(
        "--gamma",
        nargs="+",
        type=float,
        default=default_gamma,
        help="Optional per-parameter gamma used to convert delta_theta targets into phi targets.",
    )


def add_heuristic_args(
    parser,
    *,
    default_stiffness_force_gain: float,
    default_stiffness_velocity_gain: float,
    default_damping_contact_gain: float,
    default_damping_velocity_gain: float,
    default_stiffness_delta_clip: float,
    default_damping_delta_clip: float,
    default_sample_weight_contact_gain: float,
    default_sample_weight_velocity_gain: float,
):
    parser.add_argument(
        "--stiffness-force-gain",
        type=float,
        default=default_stiffness_force_gain,
        help="How aggressively large contact load should reduce stiffness targets.",
    )
    parser.add_argument(
        "--stiffness-velocity-gain",
        type=float,
        default=default_stiffness_velocity_gain,
        help="Extra stiffness reduction when contact load and velocity error are both large.",
    )
    parser.add_argument(
        "--damping-contact-gain",
        type=float,
        default=default_damping_contact_gain,
        help="How aggressively contact load should increase damping targets.",
    )
    parser.add_argument(
        "--damping-velocity-gain",
        type=float,
        default=default_damping_velocity_gain,
        help="How aggressively velocity error should increase damping targets.",
    )
    parser.add_argument(
        "--stiffness-delta-clip",
        type=float,
        default=default_stiffness_delta_clip,
        help="Absolute clip applied to heuristic delta_k targets.",
    )
    parser.add_argument(
        "--damping-delta-clip",
        type=float,
        default=default_damping_delta_clip,
        help="Absolute clip applied to heuristic delta_d targets.",
    )
    parser.add_argument(
        "--sample-weight-contact-gain",
        type=float,
        default=default_sample_weight_contact_gain,
        help="Extra sample weight assigned to strong-contact samples.",
    )
    parser.add_argument(
        "--sample-weight-velocity-gain",
        type=float,
        default=default_sample_weight_velocity_gain,
        help="Extra sample weight assigned to high velocity-error samples.",
    )


def load_csv_rows(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))
    if not rows:
        raise ValueError(f"No data rows found in {csv_path}.")
    return rows


def load_rbf_payload(config_path: Path) -> tuple[dict, dict]:
    with config_path.open("r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)
    rbf_payload = payload.get("rbf_admittance_compensation", payload)
    if not isinstance(rbf_payload, dict):
        raise ValueError(
            f"Invalid RBF config in {config_path}: expected an object payload."
        )
    return payload, dict(rbf_payload)


def ensure_rbf_arrays(rbf_payload: dict) -> dict:
    parameter_names = list(rbf_payload.get("parameter_names", []))
    if not parameter_names:
        raise ValueError("RBF config does not define `parameter_names`.")

    centers = np.asarray(rbf_payload.get("centers", []), dtype=np.float64)
    widths = np.asarray(rbf_payload.get("widths", []), dtype=np.float64)
    if centers.ndim == 1:
        centers = centers.reshape(1, -1)
    if widths.ndim == 1:
        widths = widths.reshape(1, -1)
    if centers.size == 0 or widths.size == 0:
        raise ValueError("RBF config must contain non-empty `centers` and `widths`.")
    if centers.shape != widths.shape:
        raise ValueError("`centers` and `widths` must have the same shape.")
    if np.any(widths <= 0.0):
        raise ValueError("`widths` must be strictly positive.")

    weights = np.asarray(rbf_payload.get("weights", []), dtype=np.float64)
    expected_shape = (centers.shape[0], len(parameter_names))
    if weights.size == 0:
        weights = np.zeros(expected_shape, dtype=np.float64)
    else:
        weights = weights.reshape(expected_shape)

    normalized = dict(rbf_payload)
    normalized["parameter_names"] = parameter_names
    normalized["centers"] = centers
    normalized["widths"] = widths
    normalized["weights"] = weights
    return normalized


def build_matrix(rows: list[dict], prefix: str, size: int) -> np.ndarray:
    return np.asarray(
        [
            [float(row[f"{prefix}_{idx}"]) for idx in range(size)]
            for row in rows
        ],
        dtype=np.float64,
    )


def build_rbf_feature_matrix(
    rows: list[dict],
    *,
    feature_prefix: str,
    feature_dim: int,
    feature_scales=None,
) -> np.ndarray:
    matrix = build_matrix(rows, feature_prefix, feature_dim)
    if feature_scales is None:
        return matrix

    feature_scales = np.asarray(feature_scales, dtype=np.float64).reshape(-1)
    if feature_scales.size != feature_dim:
        raise ValueError(
            f"`feature_scales` must have length {feature_dim}, got {feature_scales.size}."
        )
    feature_scales = np.maximum(feature_scales, 1e-9)
    return matrix / feature_scales[None, :]


def get_contact_mask(rows: list[dict]) -> np.ndarray:
    return np.asarray(
        [int(row.get("rbf_contact_active", 0)) != 0 for row in rows],
        dtype=bool,
    )


def get_apply_to_control_mask(rows: list[dict]) -> np.ndarray:
    return np.asarray(
        [int(row.get("rbf_apply_to_control", 0)) != 0 for row in rows],
        dtype=bool,
    )


def resolve_gamma(raw_gamma, parameter_dim: int) -> np.ndarray:
    if raw_gamma is None:
        return np.ones(parameter_dim, dtype=np.float64)

    gamma = np.asarray(raw_gamma, dtype=np.float64).reshape(-1)
    if gamma.size == 1:
        gamma = np.full(parameter_dim, float(gamma[0]), dtype=np.float64)
    if gamma.size != parameter_dim:
        raise ValueError(
            f"`gamma` must have length 1 or {parameter_dim}, got {gamma.size}."
        )
    if np.any(gamma <= 0.0):
        raise ValueError("`gamma` must be strictly positive.")
    return gamma


def robust_abs_scale(matrix: np.ndarray, *, quantile: float = 95.0) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("`matrix` must be 2-D.")
    scale = np.percentile(np.abs(matrix), quantile, axis=0)
    return np.maximum(scale, 1e-6)


def compute_psi_matrix(
    feature_matrix: np.ndarray,
    centers: np.ndarray,
    widths: np.ndarray,
    *,
    normalize_basis: bool = True,
) -> np.ndarray:
    feature_matrix = np.asarray(feature_matrix, dtype=np.float64)
    scaled_delta = (
        feature_matrix[:, None, :] - centers[None, :, :]
    ) / widths[None, :, :]
    sq_mahalanobis = np.sum(scaled_delta * scaled_delta, axis=2)
    psi = np.exp(-0.5 * sq_mahalanobis)
    if normalize_basis:
        denom = np.sum(psi, axis=1, keepdims=True)
        psi = np.divide(
            psi,
            np.maximum(denom, 1e-12),
            out=np.zeros_like(psi),
            where=denom > 1e-12,
        )
    return psi


def build_heuristic_label_config(args) -> HeuristicLabelConfig:
    return HeuristicLabelConfig(
        stiffness_force_gain=float(args.stiffness_force_gain),
        stiffness_velocity_gain=float(args.stiffness_velocity_gain),
        damping_contact_gain=float(args.damping_contact_gain),
        damping_velocity_gain=float(args.damping_velocity_gain),
        stiffness_delta_clip=float(args.stiffness_delta_clip),
        damping_delta_clip=float(args.damping_delta_clip),
        sample_weight_contact_gain=float(args.sample_weight_contact_gain),
        sample_weight_velocity_gain=float(args.sample_weight_velocity_gain),
        sample_weight_run_gain=float(getattr(args, "sample_weight_run_gain", 0.0)),
        run_badness_blend_gain=float(getattr(args, "run_badness_blend_gain", 0.0)),
    )


def build_heuristic_delta_targets(
    *,
    wrench_local: np.ndarray,
    velocity_error_local: np.ndarray,
    contact_mask: np.ndarray,
    parameter_names: list[str],
    label_config: HeuristicLabelConfig,
    run_badness: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    wrench_local = np.asarray(wrench_local, dtype=np.float64)
    velocity_error_local = np.asarray(velocity_error_local, dtype=np.float64)
    contact_mask = np.asarray(contact_mask, dtype=bool).reshape(-1)
    if wrench_local.shape != velocity_error_local.shape:
        raise ValueError("`wrench_local` and `velocity_error_local` must have the same shape.")
    if wrench_local.shape[0] != contact_mask.size:
        raise ValueError("`contact_mask` length mismatch.")

    wrench_scale = robust_abs_scale(wrench_local[contact_mask] if np.any(contact_mask) else wrench_local)
    velocity_scale = robust_abs_scale(
        velocity_error_local[contact_mask] if np.any(contact_mask) else velocity_error_local
    )
    normalized_wrench = np.tanh(np.abs(wrench_local) / wrench_scale[None, :])
    normalized_velocity = np.tanh(
        np.abs(velocity_error_local) / velocity_scale[None, :]
    )

    num_samples = wrench_local.shape[0]
    parameter_dim = len(parameter_names)
    delta_targets = np.zeros((num_samples, parameter_dim), dtype=np.float64)

    for parameter_idx, name in enumerate(parameter_names):
        if name not in PARAMETER_AXIS_INDEX:
            raise ValueError(
                f"Unsupported parameter name {name!r}. Supported names: {sorted(PARAMETER_AXIS_INDEX)}."
            )
        axis_idx = PARAMETER_AXIS_INDEX[name]
        contact_strength = normalized_wrench[:, axis_idx]
        velocity_strength = normalized_velocity[:, axis_idx]

        if name in STIFFNESS_PARAMETER_NAMES:
            target = -label_config.stiffness_force_gain * contact_strength * (
                1.0 + label_config.stiffness_velocity_gain * velocity_strength
            )
            target = np.clip(
                target,
                -label_config.stiffness_delta_clip,
                label_config.stiffness_delta_clip,
            )
        elif name in DAMPING_PARAMETER_NAMES:
            target = (
                label_config.damping_contact_gain * contact_strength
                + label_config.damping_velocity_gain * velocity_strength
            )
            target = np.clip(
                target,
                -label_config.damping_delta_clip,
                label_config.damping_delta_clip,
            )
        else:
            raise ValueError(f"Unhandled parameter name {name!r}.")

        delta_targets[:, parameter_idx] = target

    delta_targets[~contact_mask] = 0.0

    contact_energy = np.mean(normalized_wrench[:, :3], axis=1)
    velocity_energy = np.mean(normalized_velocity, axis=1)
    sample_weights = (
        1.0
        + label_config.sample_weight_contact_gain * contact_energy
        + label_config.sample_weight_velocity_gain * velocity_energy
    )
    sample_weights = np.where(contact_mask, sample_weights, 0.25)
    if run_badness is not None:
        sample_weights = sample_weights * (
            1.0 + label_config.sample_weight_run_gain * np.asarray(run_badness, dtype=np.float64)
        )

    debug = {
        "wrench_scale": wrench_scale.tolist(),
        "velocity_error_scale": velocity_scale.tolist(),
        "mean_contact_energy": float(np.mean(contact_energy)),
        "mean_velocity_energy": float(np.mean(velocity_energy)),
    }
    return delta_targets, sample_weights, debug


def solve_weighted_ridge(
    psi_matrix: np.ndarray,
    target_matrix: np.ndarray,
    *,
    sample_weights: np.ndarray | None = None,
    ridge_alpha: float = 1.0,
    prior_weights: np.ndarray | None = None,
    prior_alpha: float = 0.0,
) -> np.ndarray:
    psi_matrix = np.asarray(psi_matrix, dtype=np.float64)
    target_matrix = np.asarray(target_matrix, dtype=np.float64)
    if psi_matrix.ndim != 2 or target_matrix.ndim != 2:
        raise ValueError("`psi_matrix` and `target_matrix` must be 2-D.")
    if psi_matrix.shape[0] != target_matrix.shape[0]:
        raise ValueError("`psi_matrix` and `target_matrix` must have the same row count.")

    if sample_weights is None:
        sample_weights = np.ones(psi_matrix.shape[0], dtype=np.float64)
    else:
        sample_weights = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        if sample_weights.size != psi_matrix.shape[0]:
            raise ValueError("`sample_weights` length mismatch.")

    weighted_psi = psi_matrix * sample_weights[:, None]
    gram = psi_matrix.T @ weighted_psi
    identity = np.eye(psi_matrix.shape[1], dtype=np.float64)
    rhs = psi_matrix.T @ (sample_weights[:, None] * target_matrix)

    if ridge_alpha > 0.0:
        gram = gram + float(ridge_alpha) * identity
    if prior_weights is not None and prior_alpha > 0.0:
        prior_weights = np.asarray(prior_weights, dtype=np.float64)
        if prior_weights.shape != (psi_matrix.shape[1], target_matrix.shape[1]):
            raise ValueError("`prior_weights` shape mismatch.")
        gram = gram + float(prior_alpha) * identity
        rhs = rhs + float(prior_alpha) * prior_weights

    return np.linalg.solve(gram, rhs)


def compute_fit_metrics(
    psi_matrix: np.ndarray,
    target_matrix: np.ndarray,
    fitted_weights: np.ndarray,
    *,
    sample_weights: np.ndarray | None = None,
) -> dict:
    prediction = psi_matrix @ fitted_weights
    residual = prediction - target_matrix
    rmse_per_param = np.sqrt(np.mean(residual * residual, axis=0))
    metrics = {
        "rmse_per_param": rmse_per_param.tolist(),
        "rmse_mean": float(np.mean(rmse_per_param)),
        "weight_l2_norm": float(np.linalg.norm(fitted_weights)),
    }
    if sample_weights is not None:
        sample_weights = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        weighted_mse = np.sum(sample_weights[:, None] * residual * residual) / max(
            np.sum(sample_weights) * residual.shape[1],
            1e-12,
        )
        metrics["weighted_rmse"] = float(np.sqrt(weighted_mse))
    return metrics


def build_output_payload(
    *,
    source_payload: dict,
    source_rbf_payload: dict,
    updated_weights: np.ndarray,
    metadata_updates: dict,
) -> dict:
    output_payload = {}
    if isinstance(source_payload, dict):
        output_payload.update(source_payload)

    metadata = {}
    if isinstance(source_payload, dict) and isinstance(source_payload.get("metadata"), dict):
        metadata.update(source_payload["metadata"])
    metadata.update(metadata_updates)
    output_payload["metadata"] = metadata

    output_rbf_payload = dict(source_rbf_payload)
    output_rbf_payload["centers"] = np.asarray(source_rbf_payload["centers"], dtype=np.float64).tolist()
    output_rbf_payload["widths"] = np.asarray(source_rbf_payload["widths"], dtype=np.float64).tolist()
    output_rbf_payload["weights"] = np.asarray(updated_weights, dtype=np.float64).tolist()
    output_rbf_payload["parameter_names"] = list(source_rbf_payload["parameter_names"])
    output_payload["rbf_admittance_compensation"] = output_rbf_payload
    return output_payload


def group_rows_by_run(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        run_id = str(row.get("run_id", ""))
        grouped.setdefault(run_id, []).append(row)
    for run_rows in grouped.values():
        run_rows.sort(key=lambda row: int(row.get("step_idx", 0)))
    return grouped


def compute_run_metrics(rows: list[dict]) -> dict:
    velocity_error = np.asarray(
        [float(row.get("velocity_error_norm", 0.0)) for row in rows],
        dtype=np.float64,
    )
    wrench_world = np.asarray(
        [float(row.get("wrench_world_norm", 0.0)) for row in rows],
        dtype=np.float64,
    )
    contact_force = np.asarray(
        [float(row.get("rbf_contact_norms_0", 0.0)) for row in rows],
        dtype=np.float64,
    )
    contact_torque = np.asarray(
        [float(row.get("rbf_contact_norms_1", 0.0)) for row in rows],
        dtype=np.float64,
    )
    contact_mask = np.asarray(
        [int(row.get("rbf_contact_active", 0)) != 0 for row in rows],
        dtype=bool,
    )
    return {
        "num_steps": int(len(rows)),
        "final_velocity_error_norm": float(velocity_error[-1]) if velocity_error.size else 0.0,
        "mean_velocity_error_norm": float(np.mean(velocity_error)) if velocity_error.size else 0.0,
        "mean_wrench_world_norm": float(np.mean(wrench_world)) if wrench_world.size else 0.0,
        "peak_wrench_world_norm": float(np.max(wrench_world)) if wrench_world.size else 0.0,
        "mean_contact_force_norm": float(np.mean(contact_force)) if contact_force.size else 0.0,
        "mean_contact_torque_norm": float(np.mean(contact_torque)) if contact_torque.size else 0.0,
        "contact_ratio": float(np.mean(contact_mask)) if contact_mask.size else 0.0,
    }


def score_run(metrics: dict) -> float:
    return float(
        3.0 * metrics["final_velocity_error_norm"]
        + 1.0 * metrics["mean_velocity_error_norm"]
        + 0.4 * metrics["mean_contact_force_norm"]
        + 0.25 * metrics["mean_contact_torque_norm"]
        + 0.1 * metrics["peak_wrench_world_norm"]
    )


def compute_run_badness(run_metrics_by_id: dict[str, dict]) -> dict[str, float]:
    if not run_metrics_by_id:
        return {}

    sorted_items = sorted(
        run_metrics_by_id.items(),
        key=lambda item: item[1]["score"],
    )
    if len(sorted_items) == 1:
        run_id, _ = sorted_items[0]
        return {run_id: 0.0}

    denom = max(len(sorted_items) - 1, 1)
    return {
        run_id: rank / denom
        for rank, (run_id, _) in enumerate(sorted_items)
    }


def clip_weight_update(
    updated_weights: np.ndarray,
    reference_weights: np.ndarray,
    *,
    max_abs_step,
) -> np.ndarray:
    if max_abs_step is None:
        return np.asarray(updated_weights, dtype=np.float64)

    delta = np.asarray(updated_weights, dtype=np.float64) - np.asarray(
        reference_weights,
        dtype=np.float64,
    )
    max_abs_step = np.asarray(max_abs_step, dtype=np.float64)
    delta = np.clip(delta, -max_abs_step, max_abs_step)
    return np.asarray(reference_weights, dtype=np.float64) + delta
