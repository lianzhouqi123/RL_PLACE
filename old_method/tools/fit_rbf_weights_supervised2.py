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
RBF_DELTA_MAX_BY_PARAMETER = {
    name: 30.0 for name in RBF_ALL_PARAMETER_NAMES[:6]
}
RBF_DELTA_MAX_BY_PARAMETER.update(
    {name: 80.0 for name in RBF_ALL_PARAMETER_NAMES[6:]}
)
RBF_THETA_MIN_BY_PARAMETER = {
    name: 40.0 for name in RBF_ALL_PARAMETER_NAMES[:6]
}
RBF_THETA_MIN_BY_PARAMETER.update(
    {name: 120.0 for name in RBF_ALL_PARAMETER_NAMES[6:]}
)
RBF_THETA_MAX_BY_PARAMETER = {
    name: 220.0 for name in RBF_ALL_PARAMETER_NAMES[:6]
}
RBF_THETA_MAX_BY_PARAMETER.update(
    {name: 600.0 for name in RBF_ALL_PARAMETER_NAMES[6:]}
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
    # Direct-residual labels: RBF output is added to the current RL nominal K/D.
    # These defaults intentionally target the same scale as comp2's residual clip.
    "stiffness_force_gain": 20.0,
    "stiffness_velocity_gain": 0.5,
    "damping_contact_gain": 30.0,
    "damping_velocity_gain": 50.0,
    "stiffness_delta_clip": 30.0,
    "damping_delta_clip": 80.0,
    "sample_weight_contact_gain": 2.0,
    "sample_weight_velocity_gain": 1.0,
}


def build_parameter_vector(parameter_names, values_by_parameter):
    missing_names = [
        name for name in parameter_names if name not in values_by_parameter
    ]
    if missing_names:
        raise KeyError(f"Missing parameter defaults for {missing_names}.")
    return [float(values_by_parameter[name]) for name in parameter_names]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fit a direct-residual RBF weight matrix W from a demo CSV. "
            "The fitted RBF output is interpreted by rl_env_rbf_comp2 as "
            "`theta_apply = theta_nominal_from_RL + gamma * W^T psi(z)`."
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
    wrench_local = build_matrix(selected_rows, "rbf_wrench_local", 6)
    velocity_error_local = build_matrix(selected_rows, "rbf_velocity_error_local", 6)
    psi_matrix = compute_psi_matrix(
        feature_matrix,
        centers,
        widths,
        normalize_basis=args.normalize_basis,
    )

    label_config = build_heuristic_label_config(args)
    residual_targets, sample_weights, label_debug = build_heuristic_delta_targets(
        wrench_local=wrench_local,
        velocity_error_local=velocity_error_local,
        contact_mask=selected_contact_mask,
        parameter_names=parameter_names,
        label_config=label_config,
    )
    phi_targets = residual_targets / gamma[None, :]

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

    delta_max = build_parameter_vector(parameter_names, RBF_DELTA_MAX_BY_PARAMETER)
    theta_min = build_parameter_vector(parameter_names, RBF_THETA_MIN_BY_PARAMETER)
    theta_max = build_parameter_vector(parameter_names, RBF_THETA_MAX_BY_PARAMETER)
    metadata_updates = {
        "generated_by": "tools/fit_rbf_weights_supervised2.py",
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
        "residual_mode": "direct_nominal_plus_rbf",
        "runtime_delta_max": delta_max,
        "runtime_theta_min": theta_min,
        "runtime_theta_max": theta_max,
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
    output_rbf_payload = output_payload["rbf_admittance_compensation"]
    output_rbf_payload["residual_mode"] = "direct_nominal_plus_rbf"
    output_rbf_payload["gamma"] = gamma.tolist()
    output_rbf_payload["delta_max"] = delta_max
    output_rbf_payload["theta_min"] = theta_min
    output_rbf_payload["theta_max"] = theta_max
    output_rbf_payload["regress_to_nominal_when_inactive"] = False

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(output_payload, file_obj, indent=2)

    print(f"Wrote direct-residual supervised W init to {args.output_path}")
    print(f"psi_matrix shape: {psi_matrix.shape}")
    print(f"target shape: {phi_targets.shape}")
    print(f"weight shape: {fitted_weights.shape}")
    print(f"fit rmse mean: {fit_metrics['rmse_mean']:.6f}")


if __name__ == "__main__":
    main()
