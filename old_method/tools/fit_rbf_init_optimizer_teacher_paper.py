import argparse
import json
import sys
from pathlib import Path

import numpy as np


DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_DIR.parent
TOOLS_DIR = PROJECT_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import old_method.tools.finetune_rbf_weights_onpolicy_paper as finetune_paper  # noqa: E402
from old_method.tools.fit_rbf_weights_supervised_paper import (  # noqa: E402
    compute_per_output_fit_metrics,
    solve_per_output_weighted_ridge,
)
from old_method.tools.rbf_weight_fitting_common import (  # noqa: E402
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


DEFAULT_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_paper_1"
DEFAULT_OUTPUT_NAME = "rbf_weight_init_supervised.json"


def _add_vector_arg(parser, option_name: str, *, default, help_text: str) -> None:
    parser.add_argument(
        option_name,
        nargs="+",
        type=float,
        default=default,
        help=help_text,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fit a paper-version RBF initial W using the offline optimizer-teacher "
            "labels instead of the old heuristic supervised labels. This is intended "
            "as an alternative initializer before on-policy training."
        )
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--csv-path", type=Path, default=None)
    parser.add_argument("--rbf-config-path", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument(
        "--feature-prefix",
        type=str,
        default="rbf_feature_z_raw",
        help="CSV column prefix used to reconstruct RBF inputs.",
    )
    parser.add_argument(
        "--expected-parameter-interface",
        type=str,
        default="full_12d",
        choices=["match_input_config", "core_6d", "full_12d", "full_18d"],
        help="Optimizer teacher can generate K/D labels, plus dxd labels for full_18d configs.",
    )
    parser.add_argument(
        "--dataset-mode",
        type=str,
        default="contact",
        choices=["contact", "all"],
        help="Which rows should receive optimizer-teacher labels.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=2000,
        help="Maximum selected rows to fit. Use 0 or negative to use all selected rows.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=7,
        help="Seed used when max-samples subsamples the selected rows.",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=0.5,
        help="Ridge regularization used to fit W from optimizer-teacher labels.",
    )
    parser.add_argument(
        "--normalize-basis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize RBF activations so each psi row sums to one.",
    )
    cfg = finetune_paper.config
    for option_name, config_key, help_text in [
        ("--teacher-horizon-sec", "teacher_horizon_sec", "Offline optimizer replay horizon in seconds."),
        ("--teacher-dt", "teacher_dt", "Offline optimizer integration dt; match saved CSV row period."),
        ("--teacher-objective-w", "teacher_objective_w", "Offline optimizer objective blend weight."),
        ("--teacher-damping-scale", "teacher_damping_scale", "Fallback D = scale * sqrt(M * K) factor."),
        ("--teacher-delta-regularization", "teacher_delta_regularization", "L2 regularization on delta K/D labels."),
        ("--teacher-delta-rate-regularization", "teacher_delta_rate_regularization", "Compatibility parameter; kept at 0 for independent labels."),
        ("--teacher-target-scale", "teacher_target_scale", "Scale applied to optimizer-teacher delta K/D/dxd labels before fitting."),
        ("--teacher-ftol", "teacher_ftol", "Coordinate-search objective/step tolerance."),
        ("--teacher-finite-diff-eps", "teacher_finite_diff_eps", "Minimum initial coordinate-search step."),
    ]:
        parser.add_argument(
            option_name,
            type=float,
            default=cfg[config_key],
            help=help_text,
        )
    parser.add_argument(
        "--teacher-maxiter",
        type=int,
        default=cfg["teacher_maxiter"],
        help="Maximum coordinate-search sweeps for each teacher solve.",
    )
    parser.add_argument(
        "--teacher-accept-failed-improvement",
        action=argparse.BooleanOptionalAction,
        default=cfg["teacher_accept_failed_improvement"],
        help="Compatibility flag; current NumPy teacher accepts only objective-improving deltas.",
    )
    for option_name, config_key, help_text in [
        ("--teacher-force-clip", "teacher_force_clip", "Per-axis wrench clip for offline replay."),
        ("--teacher-k-min", "teacher_k_min", "Per-axis minimum applied K in the teacher."),
        ("--teacher-k-max", "teacher_k_max", "Per-axis maximum applied K in the teacher."),
        ("--teacher-d-min", "teacher_d_min", "Per-axis minimum applied D in the teacher."),
        ("--teacher-d-max", "teacher_d_max", "Per-axis maximum applied D in the teacher."),
        ("--teacher-md", "teacher_md", "Per-axis admittance mass used by the teacher."),
        ("--teacher-error-weights", "teacher_error_weights", "Per-axis error weights for the teacher."),
        ("--teacher-velocity-error-weights", "teacher_velocity_error_weights", "Per-axis velocity-error weights for the teacher."),
        ("--delta-K-max", "delta_K_max", "Per-axis maximum absolute stiffness residual target."),
        ("--delta-D-max", "delta_D_max", "Per-axis maximum damping residual target."),
    ]:
        _add_vector_arg(
            parser,
            option_name,
            default=cfg[config_key],
            help_text=help_text,
        )
    return parser.parse_args()


def resolve_paths(args) -> None:
    args.result_dir = Path(args.result_dir)
    if args.csv_path is None:
        args.csv_path = args.result_dir / "rbf_input_samples_shadow.csv"
    if args.rbf_config_path is None:
        args.rbf_config_path = args.result_dir / "rbf_cluster_config.json"
    if args.output_path is None:
        args.output_path = args.result_dir / DEFAULT_OUTPUT_NAME


def select_rows(rows: list[dict], *, dataset_mode: str, max_samples: int, seed: int):
    contact_mask = get_contact_mask(rows)
    dataset_mask = (
        contact_mask.copy()
        if str(dataset_mode) == "contact"
        else np.ones(len(rows), dtype=bool)
    )
    selected_indices = np.flatnonzero(dataset_mask)
    if selected_indices.size == 0:
        raise ValueError("No rows selected. Check dataset_mode and CSV contact flags.")
    if int(max_samples) > 0 and selected_indices.size > int(max_samples):
        rng = np.random.default_rng(int(seed))
        selected_indices = np.sort(
            rng.choice(selected_indices, size=int(max_samples), replace=False)
        )
    selected_rows = [rows[int(idx)] for idx in selected_indices]
    return selected_rows, contact_mask, selected_indices


def main():
    args = parse_args()
    resolve_paths(args)

    print("Optimizer-teacher initializer config:")
    for key, value in vars(args).items():
        print(f"  {key} = {value}")

    rows = load_csv_rows(args.csv_path)
    source_payload, raw_rbf_payload = load_rbf_payload(args.rbf_config_path)
    rbf_payload = ensure_rbf_arrays(raw_rbf_payload)
    centers = rbf_payload["centers"]
    widths = rbf_payload["widths"]
    parameter_names = list(rbf_payload["parameter_names"])
    validate_parameter_interface(parameter_names, args.expected_parameter_interface)
    parameter_interface = infer_parameter_interface_name(parameter_names)
    feature_scales = np.asarray(
        rbf_payload.get("feature_scales", np.ones(centers.shape[1], dtype=np.float64)),
        dtype=np.float64,
    ).reshape(-1)

    selected_rows, contact_mask, selected_indices = select_rows(
        rows,
        dataset_mode=args.dataset_mode,
        max_samples=args.max_samples,
        seed=args.sample_seed,
    )
    feature_matrix = build_rbf_feature_matrix(
        selected_rows,
        feature_prefix=args.feature_prefix,
        feature_dim=centers.shape[1],
        feature_scales=feature_scales if args.feature_prefix.endswith("_raw") else None,
    )
    psi_matrix = compute_psi_matrix(
        feature_matrix,
        centers,
        widths,
        normalize_basis=bool(args.normalize_basis),
    )
    phi_star, lambda_weight, label_debug = (
        finetune_paper.build_optimizer_teacher_phi_star_and_lambda_weight(
            candidate_rows=rows,
            fitting_rows=selected_rows,
            parameter_names=parameter_names,
            args=args,
        )
    )
    fitted_weights = solve_per_output_weighted_ridge(
        psi_matrix,
        phi_star,
        lambda_weight,
        ridge_alpha=float(args.ridge_alpha),
    )
    fit_metrics = compute_per_output_fit_metrics(
        psi_matrix,
        phi_star,
        fitted_weights,
        lambda_weight,
    )

    metadata_updates = {
        "generated_by": "tools/fit_rbf_init_optimizer_teacher_paper.py",
        "paper_fit_version": "optimizer_teacher_initial_ridge",
        "source_csv": str(args.csv_path),
        "source_rbf_config": str(args.rbf_config_path),
        "dataset_mode": str(args.dataset_mode),
        "num_rows_total": int(len(rows)),
        "num_rows_selected_before_subsample": int(np.sum(contact_mask))
        if args.dataset_mode == "contact"
        else int(len(rows)),
        "num_rows_used": int(len(selected_rows)),
        "selected_row_indices": [int(idx) for idx in selected_indices.tolist()],
        "feature_prefix": str(args.feature_prefix),
        "feature_dim": int(centers.shape[1]),
        "num_basis": int(centers.shape[0]),
        "parameter_names": list(parameter_names),
        "parameter_interface": parameter_interface,
        "expected_parameter_interface": str(args.expected_parameter_interface),
        "feature_scales": feature_scales.tolist(),
        "normalize_basis": bool(args.normalize_basis),
        "ridge_alpha": float(args.ridge_alpha),
        "label_source": "optimizer_teacher",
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

    print(f"Wrote optimizer-teacher RBF init to {args.output_path}")
    print(f"rows total/used: {len(rows)} / {len(selected_rows)}")
    print(f"psi_matrix shape: {psi_matrix.shape}")
    print(f"phi_star shape: {phi_star.shape}")
    print(f"weight shape: {fitted_weights.shape}")
    print(f"teacher status_counts: {label_debug.get('status_counts')}")
    print(
        "teacher max |delta K| / |delta D|: "
        f"{label_debug.get('max_abs_delta_K_target')} / "
        f"{label_debug.get('max_abs_delta_D_target')}"
    )
    print(f"weighted fit rmse mean: {fit_metrics['weighted_rmse_mean']:.6f}")


if __name__ == "__main__":
    main()
