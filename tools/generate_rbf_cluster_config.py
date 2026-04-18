import argparse
import csv
import json
from pathlib import Path

import numpy as np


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
        default=Path("result/rbf_input_samples.csv"),
        help="CSV file containing logged RBF features.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("result/rbf_cluster_config.json"),
        help="Where to write the generated JSON config.",
    )
    parser.add_argument(
        "--feature-prefix",
        type=str,
        default="rbf_feature_z",
        help="CSV column prefix used for clustering.",
    )
    parser.add_argument(
        "--feature-dim",
        type=int,
        default=12,
        help="Feature dimension used by the RBF model.",
    )
    parser.add_argument(
        "--num-basis",
        type=int,
        default=128,
        help="Number of RBF basis centers to generate.",
    )
    parser.add_argument(
        "--dataset-mode",
        type=str,
        default="all",
        choices=["all", "free", "contact", "balanced"],
        help="Which subset of CSV rows to cluster.",
    )
    parser.add_argument(
        "--width-mode",
        type=str,
        default="shared_fixed",
        choices=["shared_fixed", "cluster_std"],
        help="How to generate widths.",
    )
    parser.add_argument(
        "--shared-width",
        type=float,
        default=0.35,
        help="Shared width value when `width-mode=shared_fixed`.",
    )
    parser.add_argument(
        "--width-floor",
        type=float,
        default=0.12,
        help="Minimum width when using data-driven width estimation.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=100,
        help="Maximum KMeans iterations.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-4,
        help="Convergence tolerance for KMeans center movement.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    parser.add_argument(
        "--parameter-names",
        nargs="+",
        default=["kx", "ky", "krz", "dx", "dy", "drz"],
        help="Parameter names used to size the placeholder weight matrix.",
    )
    args = parser.parse_args()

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
    centers, labels = run_kmeans(
        dataset,
        num_clusters=args.num_basis,
        max_iter=args.max_iter,
        tol=args.tol,
        seed=args.seed,
    )
    widths = build_widths(
        dataset,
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
            "width_mode": args.width_mode,
            "shared_width": args.shared_width,
            "width_floor": args.width_floor,
            "seed": args.seed,
        },
        "rbf_admittance_compensation": {
            "centers": centers.tolist(),
            "widths": widths.tolist(),
            "weights": np.zeros(
                (args.num_basis, len(args.parameter_names)),
                dtype=np.float64,
            ).tolist(),
            "parameter_names": list(args.parameter_names),
        },
    }
    with args.output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2)

    print(f"Wrote RBF cluster config to {args.output_path}")
    print(f"dataset shape: {dataset.shape}")
    print(f"centers shape: {centers.shape}")
    print(f"widths shape: {widths.shape}")


if __name__ == "__main__":
    main()
