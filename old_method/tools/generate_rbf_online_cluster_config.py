import argparse
import csv
import json
from pathlib import Path

import numpy as np

from old_method.tools.generate_rbf_cluster_config import (
    build_dataset,
    build_widths,
    compute_feature_scales,
    run_kmeans,
    sort_centers_by_norm,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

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

CONFIG = {
    "csv_path": PROJECT_ROOT / "result" / "rbf_online_1" / "rbf_input_samples_shadow.csv",
    "output_path": PROJECT_ROOT / "result" / "rbf_online_1" / "rbf_cluster_config.json",
    "feature_prefix": "rbf_feature_z_raw",
    "source_feature_dim": 60,
    "feature_mode": FEATURE_MODE_5X6D,
    "num_basis": 32,
    "dataset_mode": "all",
    "normalize_features": True,
    "feature_scale_quantile": 95.0,
    "feature_scale_floor": 0.02,
    "width_mode": "shared_fixed",
    "shared_width": 0.5,
    "width_floor": 0.12,
    "max_iter": 100,
    "tol": 1e-4,
    "seed": 0,
}


def _build_vector_column_names(prefix: str, size: int) -> list[str]:
    return [f"{prefix}_{idx}" for idx in range(size)]


def force_only_window_indices(source_feature_dim: int, *, frame_dim: int = 12) -> np.ndarray:
    if int(source_feature_dim) % int(frame_dim) != 0:
        raise ValueError(
            "`source_feature_dim` must be a multiple of 12 for force-only extraction, "
            f"got {source_feature_dim}."
        )
    window_size = int(source_feature_dim) // int(frame_dim)
    indices = []
    for frame_idx in range(window_size):
        base = frame_idx * int(frame_dim)
        indices.extend(range(base, base + 6))
    return np.asarray(indices, dtype=np.int64)


def resolve_feature_indices(*, source_feature_dim: int, feature_mode: str) -> np.ndarray:
    feature_mode = str(feature_mode)
    if feature_mode == FEATURE_MODE_5X12D:
        return np.arange(int(source_feature_dim), dtype=np.int64)
    if feature_mode == FEATURE_MODE_5X6D:
        if int(source_feature_dim) == 30:
            return np.arange(30, dtype=np.int64)
        return force_only_window_indices(int(source_feature_dim))
    raise ValueError(
        f"`feature_mode` must be {FEATURE_MODE_5X12D!r} or {FEATURE_MODE_5X6D!r}, "
        f"got {feature_mode!r}."
    )


def load_online_feature_matrix(
    csv_path: Path,
    *,
    feature_prefix: str,
    source_feature_dim: int,
    feature_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    with Path(csv_path).open("r", encoding="utf-8", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))
    if not rows:
        raise ValueError(f"No data rows found in {csv_path}.")

    source_columns = _build_vector_column_names(feature_prefix, int(source_feature_dim))
    missing_columns = [name for name in source_columns if name not in rows[0]]
    if missing_columns:
        raise KeyError(
            f"CSV {csv_path} is missing feature columns such as {missing_columns[:5]}."
        )
    source_matrix = np.asarray(
        [[float(row[name]) for name in source_columns] for row in rows],
        dtype=np.float64,
    )
    feature_indices = np.asarray(feature_indices, dtype=np.int64).reshape(-1)
    matrix = source_matrix[:, feature_indices]
    contact_mask = np.asarray(
        [int(row.get("rbf_contact_active", 0)) != 0 for row in rows],
        dtype=bool,
    )
    return matrix, contact_mask


def _six(values) -> list[float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        arr = np.full(6, float(arr[0]), dtype=np.float64)
    if arr.size != 6:
        raise ValueError(f"Expected scalar or 6 values, got {arr.size}.")
    return [float(value) for value in arr]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate an online-RBF cluster config from direct-RL init samples. "
            "The default extracts 5x6D force-only features from a 5x12D CSV and "
            "writes an 18D online output order [dxd, K, D]."
        )
    )
    parser.add_argument("--csv-path", type=Path, default=CONFIG["csv_path"])
    parser.add_argument("--output-path", type=Path, default=CONFIG["output_path"])
    parser.add_argument("--feature-prefix", type=str, default=CONFIG["feature_prefix"])
    parser.add_argument("--source-feature-dim", type=int, default=CONFIG["source_feature_dim"])
    parser.add_argument(
        "--feature-mode",
        type=str,
        default=CONFIG["feature_mode"],
        choices=[FEATURE_MODE_5X12D, FEATURE_MODE_5X6D],
    )
    parser.add_argument("--num-basis", type=int, default=CONFIG["num_basis"])
    parser.add_argument(
        "--dataset-mode",
        type=str,
        default=CONFIG["dataset_mode"],
        choices=["all", "free", "contact", "balanced"],
    )
    parser.add_argument(
        "--normalize-features",
        action=argparse.BooleanOptionalAction,
        default=bool(CONFIG["normalize_features"]),
    )
    parser.add_argument("--feature-scale-quantile", type=float, default=CONFIG["feature_scale_quantile"])
    parser.add_argument(
        "--feature-scale-floor",
        type=float,
        nargs="+",
        default=CONFIG["feature_scale_floor"],
    )
    parser.add_argument(
        "--width-mode",
        type=str,
        default=CONFIG["width_mode"],
        choices=["shared_fixed", "cluster_std"],
    )
    parser.add_argument("--shared-width", type=float, default=CONFIG["shared_width"])
    parser.add_argument("--width-floor", type=float, default=CONFIG["width_floor"])
    parser.add_argument("--max-iter", type=int, default=CONFIG["max_iter"])
    parser.add_argument("--tol", type=float, default=CONFIG["tol"])
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--delta-xdot-max", nargs="+", type=float, default=[0.010, 0.010, 0.005, 0.10, 0.10, 0.10])
    parser.add_argument("--delta-K-min", nargs="+", type=float, default=[-30.0] * 6)
    parser.add_argument("--delta-K-max", nargs="+", type=float, default=[30.0] * 6)
    parser.add_argument("--delta-D-min", nargs="+", type=float, default=[-80.0] * 6)
    parser.add_argument("--delta-D-max", nargs="+", type=float, default=[80.0] * 6)
    return parser.parse_args()


def main():
    args = parse_args()
    feature_indices = resolve_feature_indices(
        source_feature_dim=int(args.source_feature_dim),
        feature_mode=str(args.feature_mode),
    )
    matrix, contact_mask = load_online_feature_matrix(
        args.csv_path,
        feature_prefix=args.feature_prefix,
        source_feature_dim=int(args.source_feature_dim),
        feature_indices=feature_indices,
    )
    dataset = build_dataset(
        matrix,
        contact_mask,
        dataset_mode=args.dataset_mode,
    )
    feature_scales = compute_feature_scales(
        dataset,
        normalize_features=bool(args.normalize_features),
        feature_scale_quantile=float(args.feature_scale_quantile),
        feature_scale_floor=args.feature_scale_floor,
    )
    normalized_dataset = dataset / feature_scales[None, :]
    centers, labels = run_kmeans(
        normalized_dataset,
        num_clusters=int(args.num_basis),
        max_iter=int(args.max_iter),
        tol=float(args.tol),
        seed=int(args.seed),
    )
    widths = build_widths(
        normalized_dataset,
        centers,
        labels,
        width_mode=args.width_mode,
        shared_width=float(args.shared_width),
        width_floor=float(args.width_floor),
    )
    centers, widths = sort_centers_by_norm(centers, widths)

    delta_xdot_max = np.asarray(_six(args.delta_xdot_max), dtype=np.float64)
    delta_K_min = np.asarray(_six(args.delta_K_min), dtype=np.float64)
    delta_K_max = np.asarray(_six(args.delta_K_max), dtype=np.float64)
    delta_D_min = np.asarray(_six(args.delta_D_min), dtype=np.float64)
    delta_D_max = np.asarray(_six(args.delta_D_max), dtype=np.float64)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "generated_by": "tools/generate_rbf_online_cluster_config.py",
            "generated_from_csv": str(args.csv_path),
            "feature_prefix": str(args.feature_prefix),
            "source_feature_dim": int(args.source_feature_dim),
            "feature_source_indices": [int(idx) for idx in feature_indices.tolist()],
            "feature_dim": int(matrix.shape[1]),
            "feature_mode": str(args.feature_mode),
            "num_basis": int(args.num_basis),
            "dataset_mode": str(args.dataset_mode),
            "normalize_features": bool(args.normalize_features),
            "feature_scale_quantile": float(args.feature_scale_quantile),
            "feature_scale_floor": (
                float(args.feature_scale_floor)
                if np.asarray(args.feature_scale_floor).ndim == 0
                else [float(value) for value in args.feature_scale_floor]
            ),
            "width_mode": str(args.width_mode),
            "shared_width": float(args.shared_width),
            "width_floor": float(args.width_floor),
            "seed": int(args.seed),
            "parameter_order": "online_full_18d_dxd_k_d",
            "resolved_parameter_names": list(ONLINE_PARAMETER_NAMES),
        },
        "rbf_admittance_compensation": {
            "enabled": True,
            "apply_to_control": True,
            "feature_mode": str(args.feature_mode),
            "feature_window_size": 5,
            "feature_sample_period_sec": 0.005,
            "residual_update_period_sec": 0.025,
            "min_contact_age_for_rbf_sec": 0.025,
            "centers": centers.tolist(),
            "widths": widths.tolist(),
            "feature_scales": feature_scales.tolist(),
            "feature_source_indices": [int(idx) for idx in feature_indices.tolist()],
            "normalize_basis": True,
            "weights": np.zeros((int(args.num_basis), len(ONLINE_PARAMETER_NAMES)), dtype=np.float64).tolist(),
            "parameter_names": list(ONLINE_PARAMETER_NAMES),
            "gamma": [1.0] * 18,
            "lambda": [0.0] * 18,
            "inactive_lambda": [0.0] * 18,
            "delta_max": (
                delta_xdot_max.tolist()
                + np.maximum(np.abs(delta_K_min), np.abs(delta_K_max)).tolist()
                + np.maximum(np.abs(delta_D_min), np.abs(delta_D_max)).tolist()
            ),
            "theta_min": (-delta_xdot_max).tolist() + [40.0] * 6 + [120.0] * 6,
            "theta_max": delta_xdot_max.tolist() + [220.0] * 6 + [600.0] * 6,
        },
    }
    with args.output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2)
        file_obj.write("\n")

    print(f"Wrote online RBF cluster config to {args.output_path}")
    print(f"source matrix shape: {matrix.shape[0]} x {int(args.source_feature_dim)}")
    print(f"selected feature shape: {matrix.shape}")
    print(f"feature_mode: {args.feature_mode}")
    print(f"feature_source_indices: {feature_indices.tolist()}")
    print(f"feature_scales: {feature_scales}")
    print(f"centers shape: {centers.shape}")
    print(f"widths shape: {widths.shape}")
    print(f"parameter_names: {ONLINE_PARAMETER_NAMES}")


if __name__ == "__main__":
    main()
