import argparse
import json
from pathlib import Path

import numpy as np

from old_method.tools.rbf_weight_fitting_common import (
    add_gamma_arg,
    add_heuristic_args,
    add_shared_io_args,
    build_rbf_feature_matrix,
    build_heuristic_delta_targets,
    build_heuristic_label_config,
    build_matrix,
    build_output_payload,
    compute_fit_metrics,
    compute_psi_matrix,
    ensure_rbf_arrays,
    get_contact_mask,
    infer_parameter_interface_name,
    load_csv_rows,
    load_rbf_payload,
    resolve_gamma,
    solve_weighted_ridge,
    validate_parameter_interface,
)

config = {
    "csv_path": Path("result/rbf_spsa_res_1/rbf_input_samples_shadow.csv"),
    "rbf_config_path": Path("result/rbf_spsa_res_1/rbf_cluster_config.json"),
    "output_path": Path("result/rbf_spsa_res_1/rbf_weight_init_supervised.json"),
    "feature_prefix": "rbf_feature_z_raw",
    "expected_parameter_interface": "match_input_config",
    "dataset_mode": "contact",
    "ridge_alpha": 1.0,
    "normalize_basis": True,
    "gamma": None,
    "stiffness_force_gain": 1.2,
    "stiffness_velocity_gain": 0.6,
    "damping_contact_gain": 2.0,
    "damping_velocity_gain": 4.0,
    "stiffness_delta_clip": 2.0,
    "damping_delta_clip": 8.0,
    "sample_weight_contact_gain": 2.0,
    "sample_weight_velocity_gain": 1.0,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fit an initial supervised RBF weight matrix W from a demo CSV. "
            "This script reconstructs psi(z), builds heuristic delta_theta targets, "
            "and solves a ridge regression for W."
        )
    )
    add_shared_io_args(
        parser,
        default_output_path=config["output_path"],
        default_csv_path=config["csv_path"],
        default_rbf_config_path=config["rbf_config_path"],
        default_feature_prefix=config["feature_prefix"],
    )
    add_gamma_arg(parser, default_gamma=config["gamma"])
    add_heuristic_args(
        parser,
        default_stiffness_force_gain=config["stiffness_force_gain"],
        default_stiffness_velocity_gain=config["stiffness_velocity_gain"],
        default_damping_contact_gain=config["damping_contact_gain"],
        default_damping_velocity_gain=config["damping_velocity_gain"],
        default_stiffness_delta_clip=config["stiffness_delta_clip"],
        default_damping_delta_clip=config["damping_delta_clip"],
        default_sample_weight_contact_gain=config["sample_weight_contact_gain"],
        default_sample_weight_velocity_gain=config["sample_weight_velocity_gain"],
    )
    parser.add_argument(
        "--expected-parameter-interface",
        type=str,
        default=config["expected_parameter_interface"],
        choices=["match_input_config", "core_6d", "full_12d"],
        help=(
            "Validate the input RBF config against a named parameter interface. "
            "`match_input_config` accepts either 6D or 12D parameter outputs."
        ),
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
        help="L2 regularization used by the weighted ridge regression.",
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
    gamma = resolve_gamma(args.gamma, len(parameter_names))
    contact_mask = get_contact_mask(rows)

    dataset_mask = contact_mask.copy() if args.dataset_mode == "contact" else np.ones(
        len(rows),
        dtype=bool,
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
    wrench_local = build_matrix(selected_rows, "rbf_wrench_local", 6)
    velocity_error_local = build_matrix(selected_rows, "rbf_velocity_error_local", 6)
    psi_matrix = compute_psi_matrix(
        feature_matrix,
        centers,
        widths,
        normalize_basis=args.normalize_basis,
    )

    label_config = build_heuristic_label_config(args)
    delta_targets, sample_weights, label_debug = build_heuristic_delta_targets(
        wrench_local=wrench_local,
        velocity_error_local=velocity_error_local,
        contact_mask=selected_contact_mask,
        parameter_names=parameter_names,
        label_config=label_config,
    )
    phi_targets = delta_targets / gamma[None, :]

    fitted_weights = solve_weighted_ridge(
        psi_matrix,
        phi_targets,
        sample_weights=sample_weights,
        ridge_alpha=args.ridge_alpha,
    )
    fit_metrics = compute_fit_metrics(
        psi_matrix,
        phi_targets,
        fitted_weights,
        sample_weights=sample_weights,
    )

    metadata_updates = {
        "generated_by": "tools/fit_rbf_weights_supervised.py",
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
        "gamma": gamma.tolist(),
        "normalize_basis": bool(args.normalize_basis),
        "ridge_alpha": float(args.ridge_alpha),
        "label_config": {
            "stiffness_force_gain": label_config.stiffness_force_gain,
            "stiffness_velocity_gain": label_config.stiffness_velocity_gain,
            "damping_contact_gain": label_config.damping_contact_gain,
            "damping_velocity_gain": label_config.damping_velocity_gain,
            "stiffness_delta_clip": label_config.stiffness_delta_clip,
            "damping_delta_clip": label_config.damping_delta_clip,
            "sample_weight_contact_gain": label_config.sample_weight_contact_gain,
            "sample_weight_velocity_gain": label_config.sample_weight_velocity_gain,
        },
        "label_debug": label_debug,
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

    print(f"Wrote supervised W init to {args.output_path}")
    print(f"psi_matrix shape: {psi_matrix.shape}")
    print(f"target shape: {phi_targets.shape}")
    print(f"weight shape: {fitted_weights.shape}")
    print(f"fit rmse mean: {fit_metrics['rmse_mean']:.6f}")


if __name__ == "__main__":
    main()
