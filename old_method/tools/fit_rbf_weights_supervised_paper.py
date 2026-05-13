import argparse
import json
from pathlib import Path

import numpy as np

from old_method.tools.rbf_weight_fitting_common import (
    RBF_ALL_PARAMETER_NAMES,
    RBF_ALL_WITH_DXD_PARAMETER_NAMES,
    DXD_PARAMETER_NAMES,
    DAMPING_PARAMETER_NAMES,
    STIFFNESS_PARAMETER_NAMES,
    add_shared_io_args,
    build_matrix,
    build_output_payload,
    build_rbf_feature_matrix,
    compute_psi_matrix,
    ensure_rbf_arrays,
    get_contact_mask,
    infer_parameter_interface_name,
    load_csv_rows,
    load_rbf_payload,
    validate_parameter_interface,
)


config = {
    "csv_path": Path("result/rbf_paper_1/rbf_input_samples_shadow.csv"),
    "rbf_config_path": Path("result/rbf_paper_1/rbf_cluster_config.json"),
    "output_path": Path("result/rbf_paper_1/rbf_weight_init_supervised.json"),
    "feature_prefix": "rbf_feature_z_raw",
    "expected_parameter_interface": "full_12d",
    "dataset_mode": "contact",
    "ridge_alpha": 0.5,
    "normalize_basis": True,
    
    "k_kf": [4.0] * 6,
    "k_kv": [2.0] * 6,
    "k_df": [8.0] * 6,
    "k_dv": [12.0] * 6,
    "k_dxdf": [0.006, 0.006, 0.003, 0.06, 0.06, 0.06],
    "k_dxdv": [0.006, 0.006, 0.003, 0.06, 0.06, 0.06],
    "f_safe": [0.0] * 6,  # 原始力/力矩死区阈值；使用时按 feature_scales[:6] 归一化。
    "e_safe": [0.0] * 6,  # 原始速度误差死区阈值；使用时按 feature_scales[6:12] 归一化。
    "k_rho_f": [3.0] * 6,
    "k_rho_v": [1.5] * 6,
    "delta_K_max": [10.0] * 6,
    "delta_D_max": [30.0] * 6,
    "delta_dxd_max": [0.010, 0.010, 0.005, 0.10, 0.10, 0.10],
    "rho_max": [5.0] * 6,
}


def _six_vector(raw_value, *, name: str) -> np.ndarray:
    value = np.asarray(raw_value, dtype=np.float64).reshape(-1)
    if value.size == 1:
        value = np.full(6, float(value[0]), dtype=np.float64)
    if value.size != 6:
        raise ValueError(f"`{name}` must be a scalar or length-6 vector, got {value.size}.")
    if np.any(value < 0.0):
        raise ValueError(f"`{name}` must be non-negative.")
    return value


def _add_paper_label_args(parser: argparse.ArgumentParser) -> None:
    for option_name, config_key, help_text in [
        ("--k-kf", "k_kf", "Per-axis force gain for stiffness reduction targets."),
        ("--k-kv", "k_kv", "Per-axis velocity-error gain for stiffness reduction targets."),
        ("--k-df", "k_df", "Per-axis force gain for damping increase targets."),
        ("--k-dv", "k_dv", "Per-axis velocity-error gain for damping increase targets."),
        ("--k-dxdf", "k_dxdf", "Per-axis signed force gain for dxd velocity residual targets."),
        ("--k-dxdv", "k_dxdv", "Per-axis signed velocity-error gain for dxd velocity residual targets."),
        ("--f-safe", "f_safe", "Per-axis raw force/torque dead-zone threshold; normalized internally by feature_scales[:6]."),
        ("--e-safe", "e_safe", "Per-axis raw velocity-error dead-zone threshold; normalized internally by feature_scales[6:12]."),
        ("--k-rho-f", "k_rho_f", "Per-axis force gain for output-wise regression weights."),
        ("--k-rho-v", "k_rho_v", "Per-axis velocity-error gain for output-wise regression weights."),
        ("--delta-K-max", "delta_K_max", "Per-axis maximum absolute stiffness residual target."),
        ("--delta-D-max", "delta_D_max", "Per-axis maximum damping residual target."),
        ("--delta-dxd-max", "delta_dxd_max", "Per-axis maximum absolute dxd velocity residual target."),
        ("--rho-max", "rho_max", "Per-axis maximum regression weight."),
    ]:
        parser.add_argument(
            option_name,
            nargs="+",
            type=float,
            default=config[config_key],
            help=help_text,
        )


def _resolve_paper_label_config(args) -> dict:
    return {
        "k_kf": _six_vector(args.k_kf, name="k_kf"),
        "k_kv": _six_vector(args.k_kv, name="k_kv"),
        "k_df": _six_vector(args.k_df, name="k_df"),
        "k_dv": _six_vector(args.k_dv, name="k_dv"),
        "k_dxdf": _six_vector(args.k_dxdf, name="k_dxdf"),
        "k_dxdv": _six_vector(args.k_dxdv, name="k_dxdv"),
        "f_safe": _six_vector(args.f_safe, name="f_safe"),
        "e_safe": _six_vector(args.e_safe, name="e_safe"),
        "k_rho_f": _six_vector(args.k_rho_f, name="k_rho_f"),
        "k_rho_v": _six_vector(args.k_rho_v, name="k_rho_v"),
        "delta_K_max": _six_vector(args.delta_K_max, name="delta_K_max"),
        "delta_D_max": _six_vector(args.delta_D_max, name="delta_D_max"),
        "delta_dxd_max": _six_vector(args.delta_dxd_max, name="delta_dxd_max"),
        "rho_max": _six_vector(args.rho_max, name="rho_max"),
    }


def normalize_paper_safe_thresholds(label_config: dict, feature_scales) -> tuple[dict, dict]:
    feature_scales = np.asarray(feature_scales, dtype=np.float64).reshape(-1)
    if feature_scales.size < 12:
        raise ValueError(
            "`feature_scales` must contain at least 12 values to normalize "
            f"`f_safe` and `e_safe`, got {feature_scales.size}."
        )
    current_feature_scales = _current_12d_feature_slice(feature_scales.reshape(1, -1)).reshape(12)
    if np.any(~np.isfinite(current_feature_scales)) or np.any(current_feature_scales <= 0.0):
        raise ValueError("The active 12D `feature_scales` values must be finite and positive.")

    normalized_config = dict(label_config)
    f_safe_raw = np.asarray(label_config["f_safe"], dtype=np.float64).reshape(6)
    e_safe_raw = np.asarray(label_config["e_safe"], dtype=np.float64).reshape(6)
    f_safe_normalized = f_safe_raw / current_feature_scales[:6]
    e_safe_normalized = e_safe_raw / current_feature_scales[6:12]
    normalized_config["f_safe"] = f_safe_normalized
    normalized_config["e_safe"] = e_safe_normalized
    debug = {
        "f_safe_raw": f_safe_raw.tolist(),
        "e_safe_raw": e_safe_raw.tolist(),
        "f_safe_normalized": f_safe_normalized.tolist(),
        "e_safe_normalized": e_safe_normalized.tolist(),
        "feature_scales_for_f_safe": current_feature_scales[:6].tolist(),
        "feature_scales_for_e_safe": current_feature_scales[6:12].tolist(),
    }
    return normalized_config, debug


def _current_12d_feature_slice(feature_matrix: np.ndarray) -> np.ndarray:
    feature_matrix = np.asarray(feature_matrix, dtype=np.float64)
    if feature_matrix.ndim != 2:
        raise ValueError("`feature_matrix` must be 2-D.")
    feature_dim = int(feature_matrix.shape[1])
    if feature_dim == 12:
        return feature_matrix[:, :12]
    if feature_dim > 12 and feature_dim % 12 == 0:
        return feature_matrix[:, -12:]
    raise ValueError(
        "Paper fitting expects feature_dim == 12 or a windowed multiple of 12, "
        f"got {feature_dim}."
    )


def _validate_paper_shapes(
    *,
    feature_matrix: np.ndarray,
    parameter_names: list[str],
) -> None:
    feature_matrix = np.asarray(feature_matrix, dtype=np.float64)
    if feature_matrix.ndim != 2:
        raise ValueError("`feature_matrix` must be 2-D.")
    if feature_matrix.shape[1] != 12 and feature_matrix.shape[1] % 12 != 0:
        raise ValueError(
            "Paper fitting expects normalized RBF features with shape (N, 12) "
            "or a windowed multiple of 12: [F_ext_bar(6), e_c_bar(6)]."
        )
    if list(parameter_names) not in (RBF_ALL_PARAMETER_NAMES, RBF_ALL_WITH_DXD_PARAMETER_NAMES):
        raise ValueError(
            "Paper fitting expects full 12D or full 18D output order "
            "[kx..krz, dx..drz] optionally followed by [dxd_x..dxd_rz]. "
            f"Got {list(parameter_names)}."
        )


def build_paper_phi_star_and_lambda_weight(
    feature_matrix: np.ndarray,
    *,
    parameter_names: list[str],
    label_config: dict,
    signed_force_matrix: np.ndarray | None = None,
    signed_velocity_error_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    feature_matrix = np.asarray(feature_matrix, dtype=np.float64)
    _validate_paper_shapes(
        feature_matrix=feature_matrix,
        parameter_names=parameter_names,
    )

    current_feature_matrix = _current_12d_feature_slice(feature_matrix)
    force_bar = np.abs(current_feature_matrix[:, :6])
    velocity_error_bar = np.abs(current_feature_matrix[:, 6:12])
    signed_force_matrix = (
        np.asarray(signed_force_matrix, dtype=np.float64)
        if signed_force_matrix is not None
        else feature_matrix[:, :6]
    )
    signed_velocity_error_matrix = (
        np.asarray(signed_velocity_error_matrix, dtype=np.float64)
        if signed_velocity_error_matrix is not None
        else feature_matrix[:, 6:12]
    )
    if signed_force_matrix.shape != force_bar.shape:
        raise ValueError("`signed_force_matrix` shape mismatch.")
    if signed_velocity_error_matrix.shape != velocity_error_bar.shape:
        raise ValueError("`signed_velocity_error_matrix` shape mismatch.")

    k_kf = label_config["k_kf"][None, :]
    k_kv = label_config["k_kv"][None, :]
    k_df = label_config["k_df"][None, :]
    k_dv = label_config["k_dv"][None, :]
    k_dxdf = label_config["k_dxdf"][None, :]
    k_dxdv = label_config["k_dxdv"][None, :]
    f_safe = label_config["f_safe"][None, :]
    e_safe = label_config["e_safe"][None, :]
    k_rho_f = label_config["k_rho_f"][None, :]
    k_rho_v = label_config["k_rho_v"][None, :]
    delta_k_max = label_config["delta_K_max"][None, :]
    delta_d_max = label_config["delta_D_max"][None, :]
    delta_dxd_max = label_config["delta_dxd_max"][None, :]
    rho_max = label_config["rho_max"][None, :]
    force_excess = np.maximum(force_bar - f_safe, 0.0)
    velocity_error_excess = np.maximum(velocity_error_bar - e_safe, 0.0)

    delta_k_star = -np.clip(
        k_kf * force_excess + k_kv * velocity_error_excess,
        0.0,
        delta_k_max,
    )
    delta_d_star = np.clip(
        k_df * force_excess + k_dv * velocity_error_excess,
        0.0,
        delta_d_max,
    )
    delta_dxd_star = np.clip(
        k_dxdf * np.sign(signed_force_matrix) * force_excess
        + k_dxdv * np.sign(signed_velocity_error_matrix) * velocity_error_excess,
        -delta_dxd_max,
        delta_dxd_max,
    )

    target_by_name = {
        **{name: delta_k_star[:, idx] for idx, name in enumerate(RBF_ALL_PARAMETER_NAMES[:6])},
        **{name: delta_d_star[:, idx] for idx, name in enumerate(RBF_ALL_PARAMETER_NAMES[6:])},
        **{name: delta_dxd_star[:, idx] for idx, name in enumerate(RBF_ALL_WITH_DXD_PARAMETER_NAMES[12:])},
    }
    phi_star = np.column_stack([target_by_name[name] for name in parameter_names])

    rho = np.clip(
        1.0 + k_rho_f * force_bar + k_rho_v * velocity_error_bar,
        1.0,
        rho_max,
    )
    lambda_by_name = {
        **{name: rho[:, idx] for idx, name in enumerate(RBF_ALL_PARAMETER_NAMES[:6])},
        **{name: rho[:, idx] for idx, name in enumerate(RBF_ALL_PARAMETER_NAMES[6:])},
        **{name: rho[:, idx] for idx, name in enumerate(RBF_ALL_WITH_DXD_PARAMETER_NAMES[12:])},
    }
    lambda_weight = np.column_stack([lambda_by_name[name] for name in parameter_names])

    debug = {
        "mean_abs_force_bar": np.mean(force_bar, axis=0).tolist(),
        "mean_abs_velocity_error_bar": np.mean(velocity_error_bar, axis=0).tolist(),
        "mean_force_excess": np.mean(force_excess, axis=0).tolist(),
        "mean_velocity_error_excess": np.mean(velocity_error_excess, axis=0).tolist(),
        "mean_delta_K_star": np.mean(delta_k_star, axis=0).tolist(),
        "mean_delta_D_star": np.mean(delta_d_star, axis=0).tolist(),
        "mean_delta_dxd_star": np.mean(delta_dxd_star, axis=0).tolist(),
        "mean_lambda_weight": np.mean(lambda_weight, axis=0).tolist(),
    }
    return phi_star, lambda_weight, debug


def solve_per_output_weighted_ridge(
    psi_matrix: np.ndarray,
    target_matrix: np.ndarray,
    lambda_weight: np.ndarray,
    *,
    ridge_alpha: float,
) -> np.ndarray:
    psi_matrix = np.asarray(psi_matrix, dtype=np.float64)
    target_matrix = np.asarray(target_matrix, dtype=np.float64)
    lambda_weight = np.asarray(lambda_weight, dtype=np.float64)
    if psi_matrix.ndim != 2:
        raise ValueError("`psi_matrix` must be 2-D.")
    if target_matrix.ndim != 2 or lambda_weight.ndim != 2:
        raise ValueError("`target_matrix` and `lambda_weight` must be 2-D.")
    if target_matrix.shape != lambda_weight.shape:
        raise ValueError("`target_matrix` and `lambda_weight` shape mismatch.")
    if psi_matrix.shape[0] != target_matrix.shape[0]:
        raise ValueError("`psi_matrix` and `target_matrix` row count mismatch.")
    if np.any(lambda_weight < 0.0):
        raise ValueError("`lambda_weight` must be non-negative.")

    num_basis = psi_matrix.shape[1]
    output_dim = target_matrix.shape[1]
    identity = np.eye(num_basis, dtype=np.float64)
    weights = np.empty((num_basis, output_dim), dtype=np.float64)
    for output_idx in range(output_dim):
        weight_col = lambda_weight[:, output_idx]
        weighted_psi = psi_matrix * weight_col[:, None]
        lhs = psi_matrix.T @ weighted_psi + float(ridge_alpha) * identity
        rhs = psi_matrix.T @ (weight_col * target_matrix[:, output_idx])
        weights[:, output_idx] = np.linalg.solve(lhs, rhs)
    return weights


def compute_per_output_fit_metrics(
    psi_matrix: np.ndarray,
    target_matrix: np.ndarray,
    fitted_weights: np.ndarray,
    lambda_weight: np.ndarray,
) -> dict:
    prediction = np.asarray(psi_matrix, dtype=np.float64) @ np.asarray(
        fitted_weights,
        dtype=np.float64,
    )
    target_matrix = np.asarray(target_matrix, dtype=np.float64)
    lambda_weight = np.asarray(lambda_weight, dtype=np.float64)
    if prediction.shape != target_matrix.shape or prediction.shape != lambda_weight.shape:
        raise ValueError("Prediction, target and lambda_weight shapes must match.")

    residual = prediction - target_matrix
    rmse_per_param = np.sqrt(np.mean(residual * residual, axis=0))
    weighted_mse_per_param = np.sum(lambda_weight * residual * residual, axis=0) / np.maximum(
        np.sum(lambda_weight, axis=0),
        1e-12,
    )
    return {
        "rmse_per_param": rmse_per_param.tolist(),
        "rmse_mean": float(np.mean(rmse_per_param)),
        "weighted_rmse_per_param": np.sqrt(weighted_mse_per_param).tolist(),
        "weighted_rmse_mean": float(np.mean(np.sqrt(weighted_mse_per_param))),
        "weight_l2_norm": float(np.linalg.norm(fitted_weights)),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fit the paper-version initial RBF weight matrix W. The script keeps the "
            "RBF centers/normalization/activations fixed, builds per-axis residual "
            "targets and per-output regression weights, then solves W column by column."
        )
    )
    add_shared_io_args(
        parser,
        default_output_path=config["output_path"],
        default_csv_path=config["csv_path"],
        default_rbf_config_path=config["rbf_config_path"],
        default_feature_prefix=config["feature_prefix"],
    )
    _add_paper_label_args(parser)
    parser.add_argument(
        "--expected-parameter-interface",
        type=str,
        default=config["expected_parameter_interface"],
        choices=["match_input_config", "core_6d", "full_12d", "full_18d"],
        help="Paper fitting should normally use `full_12d`; use `full_18d` only when dxd compensation is enabled.",
    )
    parser.add_argument(
        "--dataset-mode",
        type=str,
        default=config["dataset_mode"],
        choices=["contact", "all"],
        help="Which samples from the CSV should participate in supervised fitting.",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=config["ridge_alpha"],
        help="kappa_1 in the paper weighted ridge regression.",
    )
    parser.add_argument(
        "--normalize-basis",
        action="store_true",
        default=bool(config["normalize_basis"]),
        help="Normalize RBF activations so each psi row sums to one.",
    )
    parser.add_argument(
        "--no-normalize-basis",
        action="store_false",
        dest="normalize_basis",
        help="Disable basis normalization when reconstructing psi.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("Using config:")
    for key, value in config.items():
        print(f"  {key} = {value}")
    print("Resolved runtime args:")
    for key, value in vars(args).items():
        print(f"  {key} = {value}")

    rows = load_csv_rows(args.csv_path)
    source_payload, raw_rbf_payload = load_rbf_payload(args.rbf_config_path)
    rbf_payload = ensure_rbf_arrays(raw_rbf_payload)

    centers = rbf_payload["centers"]
    widths = rbf_payload["widths"]
    parameter_names = rbf_payload["parameter_names"]
    feature_scales = np.asarray(
        rbf_payload.get("feature_scales", np.ones(centers.shape[1], dtype=np.float64)),
        dtype=np.float64,
    ).reshape(-1)
    validate_parameter_interface(parameter_names, args.expected_parameter_interface)
    parameter_interface = infer_parameter_interface_name(parameter_names)
    contact_mask = get_contact_mask(rows)

    dataset_mask = (
        contact_mask.copy()
        if args.dataset_mode == "contact"
        else np.ones(len(rows), dtype=bool)
    )
    if not np.any(dataset_mask):
        raise ValueError("No samples selected by the current dataset_mode.")

    selected_rows = [row for row, keep in zip(rows, dataset_mask) if keep]
    selected_contact_mask = contact_mask[dataset_mask]
    feature_matrix = build_rbf_feature_matrix(
        selected_rows,
        feature_prefix=args.feature_prefix,
        feature_dim=centers.shape[1],
        feature_scales=feature_scales if args.feature_prefix.endswith("_raw") else None,
    )
    signed_force_matrix = build_matrix(selected_rows, "rbf_wrench_local", 6)
    signed_velocity_error_matrix = build_matrix(
        selected_rows,
        "rbf_velocity_error_local",
        6,
    )
    if args.feature_prefix.endswith("_raw"):
        active_feature_scales = _current_12d_feature_slice(feature_scales.reshape(1, -1)).reshape(12)
        signed_force_matrix = signed_force_matrix / active_feature_scales[:6][None, :]
        signed_velocity_error_matrix = (
            signed_velocity_error_matrix / active_feature_scales[6:12][None, :]
        )
    psi_matrix = compute_psi_matrix(
        feature_matrix,
        centers,
        widths,
        normalize_basis=args.normalize_basis,
    )

    label_config_raw = _resolve_paper_label_config(args)
    label_config, label_safe_threshold_debug = normalize_paper_safe_thresholds(
        label_config_raw,
        feature_scales,
    )
    phi_star, lambda_weight, label_debug = build_paper_phi_star_and_lambda_weight(
        feature_matrix,
        parameter_names=parameter_names,
        label_config=label_config,
        signed_force_matrix=signed_force_matrix,
        signed_velocity_error_matrix=signed_velocity_error_matrix,
    )
    fitted_weights = solve_per_output_weighted_ridge(
        psi_matrix,
        phi_star,
        lambda_weight,
        ridge_alpha=args.ridge_alpha,
    )
    fit_metrics = compute_per_output_fit_metrics(
        psi_matrix,
        phi_star,
        fitted_weights,
        lambda_weight,
    )

    metadata_updates = {
        "generated_by": "tools/fit_rbf_weights_supervised_paper.py",
        "paper_fit_version": "per_axis_targets_per_output_weights",
        "source_csv": str(args.csv_path),
        "source_rbf_config": str(args.rbf_config_path),
        "dataset_mode": args.dataset_mode,
        "num_rows_total": int(len(rows)),
        "num_rows_used": int(len(selected_rows)),
        "num_contact_rows_used": int(np.sum(selected_contact_mask)),
        "feature_prefix": args.feature_prefix,
        "feature_dim": int(centers.shape[1]),
        "num_basis": int(centers.shape[0]),
        "parameter_names": list(parameter_names),
        "parameter_interface": parameter_interface,
        "expected_parameter_interface": args.expected_parameter_interface,
        "feature_scales": feature_scales.tolist(),
        "normalize_basis": bool(args.normalize_basis),
        "ridge_alpha": float(args.ridge_alpha),
        "label_config": {
            key: np.asarray(value, dtype=np.float64).tolist()
            for key, value in label_config.items()
        },
        "label_config_raw": {
            key: np.asarray(value, dtype=np.float64).tolist()
            for key, value in label_config_raw.items()
        },
        "safe_threshold_normalization": label_safe_threshold_debug,
        "label_debug": label_debug,
        "phi_star_shape": list(phi_star.shape),
        "lambda_weight_shape": list(lambda_weight.shape),
        "fit_metrics": fit_metrics,
    }
    output_payload = build_output_payload(
        source_payload=source_payload,
        source_rbf_payload=rbf_payload,
        updated_weights=fitted_weights,
        metadata_updates=metadata_updates,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(output_payload, file_obj, indent=2)

    print(f"Wrote paper supervised W init to {args.output_path}")
    print(f"psi_matrix shape: {psi_matrix.shape}")
    print(f"phi_star shape: {phi_star.shape}")
    print(f"lambda_weight shape: {lambda_weight.shape}")
    print(f"weight shape: {fitted_weights.shape}")
    print(f"weighted fit rmse mean: {fit_metrics['weighted_rmse_mean']:.6f}")


if __name__ == "__main__":
    main()
