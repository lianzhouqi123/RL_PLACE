import argparse
import csv
import json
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


def resolve_parameter_names(parameter_interface: str):
    parameter_interface = str(parameter_interface).strip().lower()
    if parameter_interface == "core_6d":
        return list(RBF_CORE_PARAMETER_NAMES)
    if parameter_interface == "full_12d":
        return list(RBF_ALL_PARAMETER_NAMES)
    if parameter_interface == "full_18d":
        return list(RBF_ALL_WITH_DXD_PARAMETER_NAMES)
    raise ValueError(
        "`parameter_interface` must be one of ['core_6d', 'full_12d', 'full_18d'], "
        f"got {parameter_interface!r}."
    )


CONFIG = {
    "csv_path": Path("result/rbf_paper_1/rbf_input_samples_shadow.csv"),
    "output_path": Path("result/rbf_paper_1/rbf_cluster_config.json"),
    "feature_prefix": "rbf_feature_z_raw",
    "feature_dim": 60,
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
    "parameter_interface": "full_12d",
}


def load_feature_matrix(csv_path: Path, *, feature_prefix: str, feature_dim: int):
    with csv_path.open("r", encoding="utf-8", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))
    if not rows:
        raise ValueError(f"No data rows found in {csv_path}.")

    matrix = np.asarray(
        [
            [
                float(row[f"{feature_prefix}_{dim_idx}"])
                for dim_idx in range(feature_dim)
            ]
            for row in rows
        ],
        dtype=np.float64,
    )
    contact_mask = np.asarray(
        [int(row.get("rbf_contact_active", 0)) != 0 for row in rows],
        dtype=bool,
    )
    return matrix, contact_mask


def compute_feature_scales(
    data: np.ndarray,
    *,
    normalize_features: bool,
    feature_scale_quantile: float,
    feature_scale_floor,
):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("`data` must be a 2-D array.")
    if not bool(normalize_features):
        return np.ones(data.shape[1], dtype=np.float64)

    floor = np.asarray(feature_scale_floor, dtype=np.float64)
    if floor.ndim == 0:
        floor = np.full(data.shape[1], float(floor), dtype=np.float64)
    else:
        floor = floor.reshape(-1)
        if floor.size != data.shape[1]:
            raise ValueError(
                "`feature_scale_floor` must be a scalar or have exactly "
                f"{data.shape[1]} elements, got {floor.size}."
            )
    if np.any(floor < 0.0):
        raise ValueError(f"`feature_scale_floor` must be non-negative, got {floor}.")

    scales = np.percentile(np.abs(data), float(feature_scale_quantile), axis=0)
    return np.maximum(scales, np.maximum(floor, 1e-9))


def build_dataset(matrix, contact_mask, *, dataset_mode: str):
    dataset_mode = str(dataset_mode).strip().lower()
    if dataset_mode == "all":
        return matrix
    if dataset_mode == "contact":
        filtered = matrix[contact_mask]
        if filtered.size == 0:
            raise ValueError("No contact samples available in CSV.")
        return filtered
    if dataset_mode == "free":
        filtered = matrix[~contact_mask]
        if filtered.size == 0:
            raise ValueError("No free-space samples available in CSV.")
        return filtered
    if dataset_mode == "balanced":
        free = matrix[~contact_mask]
        contact = matrix[contact_mask]
        if free.size == 0 or contact.size == 0:
            return matrix
        sample_size = min(free.shape[0], contact.shape[0])
        rng = np.random.default_rng(0)
        free_idx = rng.choice(free.shape[0], size=sample_size, replace=False)
        contact_idx = rng.choice(contact.shape[0], size=sample_size, replace=False)
        return np.concatenate([free[free_idx], contact[contact_idx]], axis=0)
    raise ValueError(
        f"`dataset_mode` must be one of ['all', 'contact', 'free', 'balanced'], got {dataset_mode!r}."
    )


def kmeans_pp_init(data: np.ndarray, *, num_clusters: int, rng: np.random.Generator):
    num_samples = data.shape[0]
    if num_clusters > num_samples:
        raise ValueError("`num_clusters` must not exceed the number of samples.")

    centers = np.empty((num_clusters, data.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, num_samples))
    centers[0] = data[first_idx]
    min_sq_dist = np.sum((data - centers[0]) ** 2, axis=1)

    for center_idx in range(1, num_clusters):
        total = float(np.sum(min_sq_dist))
        if total <= 1e-12:
            remaining_indices = rng.choice(
                num_samples,
                size=num_clusters - center_idx,
                replace=False,
            )
            centers[center_idx:] = data[remaining_indices]
            break
        probs = min_sq_dist / total
        selected = int(rng.choice(num_samples, p=probs))
        centers[center_idx] = data[selected]
        sq_dist = np.sum((data - centers[center_idx]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, sq_dist)
    return centers


def run_kmeans(
    data: np.ndarray,
    *,
    num_clusters: int,
    max_iter: int,
    tol: float,
    seed: int,
):
    rng = np.random.default_rng(seed)
    centers = kmeans_pp_init(data, num_clusters=num_clusters, rng=rng)

    labels = np.zeros(data.shape[0], dtype=np.int64)
    for _ in range(max_iter):
        sq_dist = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(sq_dist, axis=1)

        new_centers = centers.copy()
        for cluster_idx in range(num_clusters):
            mask = new_labels == cluster_idx
            if np.any(mask):
                new_centers[cluster_idx] = np.mean(data[mask], axis=0)
            else:
                new_centers[cluster_idx] = data[int(rng.integers(0, data.shape[0]))]

        max_shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
        centers = new_centers
        labels = new_labels
        if max_shift <= tol:
            break

    return centers, labels


def build_widths(
    data: np.ndarray,
    centers: np.ndarray,
    labels: np.ndarray,
    *,
    width_mode: str,
    shared_width: float,
    width_floor: float,
):
    width_mode = str(width_mode).strip().lower()
    num_clusters, feature_dim = centers.shape

    if width_mode == "shared_fixed":
        return np.full(
            (num_clusters, feature_dim),
            float(shared_width),
            dtype=np.float64,
        )

    if width_mode == "cluster_std":
        widths = np.empty((num_clusters, feature_dim), dtype=np.float64)
        global_std = np.std(data, axis=0)
        global_std = np.maximum(global_std, width_floor)
        for cluster_idx in range(num_clusters):
            mask = labels == cluster_idx
            if np.sum(mask) >= 2:
                widths[cluster_idx] = np.std(data[mask], axis=0)
            else:
                widths[cluster_idx] = global_std
        return np.maximum(widths, width_floor)

    raise ValueError(
        f"`width_mode` must be one of ['shared_fixed', 'cluster_std'], got {width_mode!r}."
    )


def sort_centers_by_norm(centers: np.ndarray, widths: np.ndarray):
    order = np.argsort(np.linalg.norm(centers, axis=1))
    return centers[order], widths[order]


def main():
    parser = argparse.ArgumentParser(
        description="Generate RBF centers/widths config from recorded CSV samples.",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=CONFIG["csv_path"],
        help="CSV file containing logged RBF features.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=CONFIG["output_path"],
        help="Where to write the generated JSON config.",
    )
    parser.add_argument(
        "--feature-prefix",
        type=str,
        default=CONFIG["feature_prefix"],
        help="CSV column prefix used for clustering.",
    )
    parser.add_argument(
        "--feature-dim",
        type=int,
        default=CONFIG["feature_dim"],
        help="Feature dimension used by the RBF model.",
    )
    parser.add_argument(
        "--num-basis",
        type=int,
        default=CONFIG["num_basis"],
        help="Number of RBF basis centers to generate.",
    )
    parser.add_argument(
        "--dataset-mode",
        type=str,
        default=CONFIG["dataset_mode"],
        choices=["all", "free", "contact", "balanced"],
        help="Which subset of CSV rows to cluster.",
    )
    parser.add_argument(
        "--normalize-features",
        action="store_true",
        default=bool(CONFIG["normalize_features"]),
        help="Normalize raw RBF features by data-driven feature_scales before clustering.",
    )
    parser.add_argument(
        "--no-normalize-features",
        action="store_false",
        dest="normalize_features",
        help="Disable feature normalization; equivalent to using feature_scales = ones.",
    )
    parser.add_argument(
        "--feature-scale-quantile",
        type=float,
        default=CONFIG["feature_scale_quantile"],
        help="Quantile of |rbf_feature_z_raw| used to compute feature_scales.",
    )
    parser.add_argument(
        "--feature-scale-floor",
        type=float,
        nargs="+",
        default=CONFIG["feature_scale_floor"],
        help=(
            "Minimum feature scale. Provide one scalar for all dimensions, or "
            "`feature-dim` values for per-dimension floors. Use 0 to recover "
            "the old quantile-only behavior."
        ),
    )
    parser.add_argument(
        "--width-mode",
        type=str,
        default=CONFIG["width_mode"],
        choices=["shared_fixed", "cluster_std"],
        help="How to generate widths.",
    )
    parser.add_argument(
        "--shared-width",
        type=float,
        default=CONFIG["shared_width"],
        help="Shared width value when `width-mode=shared_fixed`.",
    )
    parser.add_argument(
        "--width-floor",
        type=float,
        default=CONFIG["width_floor"],
        help="Minimum width when using data-driven width estimation.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=CONFIG["max_iter"],
        help="Maximum KMeans iterations.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=CONFIG["tol"],
        help="Convergence tolerance for KMeans center movement.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=CONFIG["seed"],
        help="Random seed.",
    )
    parser.add_argument(
        "--parameter-interface",
        type=str,
        default=CONFIG["parameter_interface"],
        choices=["core_6d", "full_12d", "full_18d"],
        help="Named parameter interface used to size the placeholder weight matrix.",
    )
    parser.add_argument(
        "--parameter-names",
        nargs="+",
        default=None,
        help=(
            "Optional explicit parameter names. When omitted, the names are resolved "
            "from `parameter-interface`."
        ),
    )
    args = parser.parse_args()

    parameter_names = (
        list(args.parameter_names)
        if args.parameter_names is not None
        else resolve_parameter_names(args.parameter_interface)
    )

    print("Using CONFIG:")
    for key, value in CONFIG.items():
        print(f"  {key} = {value}")
    print("Resolved runtime args:")
    for key, value in vars(args).items():
        print(f"  {key} = {value}")
    print(f"  resolved_parameter_names = {parameter_names}")

    matrix, contact_mask = load_feature_matrix(
        args.csv_path,
        feature_prefix=args.feature_prefix,
        feature_dim=args.feature_dim,
    )
    dataset = build_dataset(
        matrix,
        contact_mask,
        dataset_mode=args.dataset_mode,
    )
    feature_scales = compute_feature_scales(
        dataset,
        normalize_features=args.normalize_features,
        feature_scale_quantile=args.feature_scale_quantile,
        feature_scale_floor=args.feature_scale_floor,
    )
    normalized_dataset = dataset / feature_scales[None, :]
    centers, labels = run_kmeans(
        normalized_dataset,
        num_clusters=args.num_basis,
        max_iter=args.max_iter,
        tol=args.tol,
        seed=args.seed,
    )
    widths = build_widths(
        normalized_dataset,
        centers,
        labels,
        width_mode=args.width_mode,
        shared_width=args.shared_width,
        width_floor=args.width_floor,
    )
    centers, widths = sort_centers_by_norm(centers, widths)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "generated_from_csv": str(args.csv_path),
            "feature_prefix": args.feature_prefix,
            "feature_dim": args.feature_dim,
            "num_basis": args.num_basis,
            "dataset_mode": args.dataset_mode,
            "normalize_features": bool(args.normalize_features),
            "feature_scale_quantile": float(args.feature_scale_quantile),
            "feature_scale_floor": (
                float(args.feature_scale_floor)
                if np.asarray(args.feature_scale_floor).ndim == 0
                else [float(value) for value in args.feature_scale_floor]
            ),
            "width_mode": args.width_mode,
            "shared_width": args.shared_width,
            "width_floor": args.width_floor,
            "seed": args.seed,
            "parameter_interface": args.parameter_interface,
            "resolved_parameter_names": list(parameter_names),
        },
        "rbf_admittance_compensation": {
            "centers": centers.tolist(),
            "widths": widths.tolist(),
            "feature_scales": feature_scales.tolist(),
            "weights": np.zeros(
                (args.num_basis, len(parameter_names)),
                dtype=np.float64,
            ).tolist(),
            "parameter_names": list(parameter_names),
        },
    }
    with args.output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2)

    print(f"Wrote RBF cluster config to {args.output_path}")
    print(f"dataset shape: {dataset.shape}")
    print(f"feature_scales: {feature_scales}")
    print(f"centers shape: {centers.shape}")
    print(f"widths shape: {widths.shape}")


if __name__ == "__main__":
    main()
