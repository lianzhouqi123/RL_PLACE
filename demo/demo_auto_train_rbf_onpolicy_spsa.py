import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from finetune_rbf_weights_onpolicy import (  # noqa: E402
    compute_rollout_objective_metrics,
    config as FINETUNE_CONFIG,
)
from rbf_weight_fitting_common import (  # noqa: E402
    build_rbf_feature_matrix,
    build_output_payload,
    compute_psi_matrix,
    ensure_rbf_arrays,
)


DEFAULT_RBF_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_spsa_1"
DEFAULT_SPSA_DIR = DEFAULT_RBF_RESULT_DIR / "auto_train_spsa"
DEFAULT_RESET_SCRIPT = PROJECT_ROOT / "demo" / "demo_reset_pre_rl.py"
DEFAULT_SAMPLE_SCRIPT = PROJECT_ROOT / "demo" / "demo_rl_policy_run_rbf_comp.py"

DEFAULT_MAX_ITERATIONS = 20
DEFAULT_EVALS_PER_CANDIDATE = 4
DEFAULT_ENABLE_RBF_CORRECTION = True
DEFAULT_PARAMETER_SCOPE = "full_12d"
DEFAULT_SPSA_MODE = "contact_topk_basis"  # "full_weight", "low_dim", "contact_topk_basis"
DEFAULT_CONTACT_TOP_K_BASIS = 4
DEFAULT_CONTACT_OUTPUT_MODE = "group_4d"  # "group_4d" or "full_12d"

DEFAULT_LEARNING_RATE = 0.003
DEFAULT_PERTURBATION_SCALE = 0.03
DEFAULT_STABILITY_CONSTANT = 5.0
DEFAULT_ALPHA = 0.602
DEFAULT_GAMMA = 0.101
DEFAULT_MAX_ABS_WEIGHT_UPDATE = 0.03
DEFAULT_FAILURE_OBJECTIVE = 1.0e6
DEFAULT_RANDOM_SEED = 7

DEFAULT_PRE_RESET_SLEEP_SEC = 5.0
DEFAULT_SLEEP_BETWEEN_STEPS_SEC = 1.0
DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS = 2
DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC = 5.0

RBF_RESULT_DIR_ENV_VAR = "RL_PLACE_RBF_RESULT_DIR"
RBF_APPLY_TO_CONTROL_ENV_VAR = "RL_PLACE_APPLY_RBF_TO_CONTROL"
PRE_RL_TARGET_POSE_ENV_VAR = "RL_PLACE_PRE_RL_TARGET_EEF_POSE_W_JSON"
MISSING_ROS_NODES_MARKER = "Required ROS 2 nodes were not detected"
SUCCESS_MARKER = "成功插入虎钳"
CONFIG_FILENAME = "rbf_weight_onpolicy_next.json"
CSV_FILENAMES = ("rbf_input_samples.csv", "rbf_input_samples_shadow.csv")
STIFFNESS_PARAMETER_NAMES = {"kx", "ky", "kz", "krx", "kry", "krz"}
DAMPING_PARAMETER_NAMES = {"dx", "dy", "dz", "drx", "dry", "drz"}
CORE_PARAMETER_NAMES = {"kx", "ky", "krz", "dx", "dy", "drz"}
COEFFICIENT_SPSA_MODES = {"low_dim", "contact_topk_basis"}
PRE_RL_INSERT_POSE_W = np.array(
    [0.047, -0.680, -0.203, 0.64085638, 0.29883624, 0.64085638, -0.29883624],
    dtype=np.float64,
)
PRE_RL_POS_RDM_RANGE = np.array(
    [
        [-0.04, 0.04],
        [-0.04, 0.04],
        [0.05, 0.06],
        [3.0 / 180.0 * np.pi, 7.0 / 180.0 * np.pi],
    ],
    dtype=np.float64,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run automatic real-robot RBF on-policy optimization with SPSA. "
            "Each iteration evaluates plus/minus RBF candidates and updates W "
            "using the same rollout objective as tools/finetune_rbf_weights_onpolicy.py."
        )
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--reset-script", type=Path, default=DEFAULT_RESET_SCRIPT)
    parser.add_argument("--sample-script", type=Path, default=DEFAULT_SAMPLE_SCRIPT)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RBF_RESULT_DIR)
    parser.add_argument("--spsa-dir", type=Path, default=DEFAULT_SPSA_DIR)
    parser.add_argument(
        "--base-config-path",
        type=Path,
        default=None,
        help=(
            "Initial RBF config. Defaults to result-dir/rbf_weight_onpolicy_next.json, "
            "then rbf_weight_init_supervised.json, then rbf_cluster_config.json."
        ),
    )
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument(
        "--evals-per-candidate",
        type=int,
        default=DEFAULT_EVALS_PER_CANDIDATE,
        help="Repeat each plus/minus candidate this many times and average objective.",
    )
    parser.add_argument(
        "--enable-rbf-correction",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_RBF_CORRECTION,
        help="Enable RBF admittance correction during candidate rollouts.",
    )
    parser.add_argument(
        "--parameter-scope",
        type=str,
        default=DEFAULT_PARAMETER_SCOPE,
        choices=["full_12d", "all", "core_6d", "stiffness", "damping"],
        help="Subset of RBF output parameters optimized by SPSA.",
    )
    parser.add_argument(
        "--spsa-mode",
        type=str,
        default=DEFAULT_SPSA_MODE,
        choices=["full_weight", "low_dim", "contact_topk_basis"],
        help=(
            "SPSA perturbation mode. `full_weight` perturbs each selected RBF "
            "weight entry independently. `low_dim` uses one shared direction per "
            "selected admittance parameter. `contact_topk_basis` uses each selected "
            "high-activation contact basis crossed with coarse output groups."
        ),
    )
    parser.add_argument(
        "--contact-top-k-basis",
        type=int,
        default=DEFAULT_CONTACT_TOP_K_BASIS,
        help="Number of high-activation contact basis functions used by contact_topk_basis mode.",
    )
    parser.add_argument(
        "--contact-output-mode",
        type=str,
        default=DEFAULT_CONTACT_OUTPUT_MODE,
        choices=["group_4d", "full_12d"],
        help=(
            "Output directions used by contact_topk_basis mode. `group_4d` uses "
            "four coarse output groups per basis. `full_12d` uses one direction "
            "per selected admittance parameter per basis."
        ),
    )
    parser.add_argument(
        "--basis-selection-csv-path",
        type=Path,
        default=None,
        help=(
            "CSV used to choose contact top-K basis. Defaults to result-dir "
            "rbf_input_samples.csv / rbf_input_samples_shadow.csv."
        ),
    )
    parser.add_argument(
        "--contact-top-basis-indices",
        type=str,
        default=None,
        help=(
            "Comma-separated manual basis indices for contact_topk_basis mode, "
            "for example '0,3,7,12'. Overrides CSV-based selection."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument(
        "--perturbation-scale",
        type=float,
        default=DEFAULT_PERTURBATION_SCALE,
    )
    parser.add_argument(
        "--stability-constant",
        type=float,
        default=DEFAULT_STABILITY_CONSTANT,
        help="SPSA A constant in a_k = a / (k + 1 + A)^alpha.",
    )
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument(
        "--max-abs-weight-update",
        type=float,
        default=DEFAULT_MAX_ABS_WEIGHT_UPDATE,
        help="Per-iteration per-entry clipping for the SPSA update.",
    )
    parser.add_argument(
        "--failure-objective",
        type=float,
        default=DEFAULT_FAILURE_OBJECTIVE,
        help="Objective assigned only when no valid rollout objective can be computed.",
    )
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument(
        "--reset-input",
        type=str,
        default="y\n3\n",
        help="Input sent to demo_reset_pre_rl.py. Default chooses randomized mode 3.",
    )
    parser.add_argument(
        "--sample-input",
        type=str,
        default="y\n",
        help="Input sent to demo_rl_policy_run_rbf_comp.py.",
    )
    parser.add_argument(
        "--pre-reset-sleep-sec",
        type=float,
        default=DEFAULT_PRE_RESET_SLEEP_SEC,
    )
    parser.add_argument(
        "--sleep-between-steps-sec",
        type=float,
        default=DEFAULT_SLEEP_BETWEEN_STEPS_SEC,
    )
    parser.add_argument(
        "--reset-node-check-max-attempts",
        type=int,
        default=DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS,
        help=(
            "Run reset up to this many attempts when reset returns nonzero. "
            "Each reset attempt runs demo_reset_pre_rl.py once."
        ),
    )
    parser.add_argument(
        "--reset-node-check-retry-delay-sec",
        type=float,
        default=DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC,
        help="Seconds to wait between reset retries after missing ROS 2 nodes.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start from base-config-path even if auto_train_spsa/latest exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write candidate configs and logs without executing robot scripts.",
    )
    return parser.parse_args()


def resolve_paths(args):
    args.result_dir = Path(args.result_dir)
    if args.spsa_dir == DEFAULT_SPSA_DIR:
        args.spsa_dir = args.result_dir / "auto_train_spsa"
    args.state_path = args.spsa_dir / "spsa_state.json"
    args.summary_log_path = args.spsa_dir / "spsa_summary.csv"
    args.latest_config_path = args.spsa_dir / "latest" / CONFIG_FILENAME
    args.best_config_path = args.spsa_dir / "best" / CONFIG_FILENAME
    args.base_config_path = resolve_base_config_path(args)


def resolve_base_config_path(args) -> Path:
    if args.base_config_path is not None:
        return Path(args.base_config_path)

    for candidate_name in (
        "rbf_weight_onpolicy_next.json",
        "rbf_weight_init_supervised.json",
        "rbf_cluster_config.json",
    ):
        candidate_path = Path(args.result_dir) / candidate_name
        if candidate_path.exists():
            return candidate_path
    return Path(args.result_dir) / CONFIG_FILENAME


def now_string() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def format_objective(value) -> str:
    if value is None:
        return "nan"
    return f"{float(value):.6f}"


def normalize_quat_wxyz(quat) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    quat_norm = float(np.linalg.norm(quat))
    if quat_norm <= 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    quat = quat / quat_norm
    if quat[0] < 0.0:
        quat = -quat
    return quat


def quat_multiply_wxyz(q1, q2) -> np.ndarray:
    q1 = np.asarray(q1, dtype=np.float64).reshape(4)
    q2 = np.asarray(q2, dtype=np.float64).reshape(4)
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def sample_weighted_cone_tilt(rng, angle_range_rad) -> float:
    angle_range_rad = np.asarray(angle_range_rad, dtype=np.float64).reshape(2)
    low_max = float(angle_range_rad[0])
    high_max = float(angle_range_rad[1])

    if high_max <= low_max:
        return float(rng.uniform(0.0, max(low_max, 0.0)))

    low_span = max(low_max, 0.0)
    high_span = high_max - low_max
    total_weight = low_span + 2.0 * high_span
    if total_weight <= 1e-12:
        return 0.0

    selector = float(rng.uniform(0.0, total_weight))
    if selector < low_span:
        return float(rng.uniform(0.0, low_max))
    return float(rng.uniform(low_max, high_max))


def sample_pre_rl_random_pose(rng) -> dict:
    pos_noise = np.array(
        [
            rng.uniform(PRE_RL_POS_RDM_RANGE[0, 0], PRE_RL_POS_RDM_RANGE[0, 1]),
            rng.uniform(PRE_RL_POS_RDM_RANGE[1, 0], PRE_RL_POS_RDM_RANGE[1, 1]),
            rng.uniform(PRE_RL_POS_RDM_RANGE[2, 0], PRE_RL_POS_RDM_RANGE[2, 1]),
        ],
        dtype=np.float64,
    )
    tilt_angle = sample_weighted_cone_tilt(rng, PRE_RL_POS_RDM_RANGE[3])
    azimuth = float(rng.uniform(0.0, 359.5 / 180.0 * np.pi))
    q_noise = np.array(
        [
            np.cos(tilt_angle / 2.0),
            np.sin(tilt_angle / 2.0) * np.cos(azimuth),
            np.sin(tilt_angle / 2.0) * np.sin(azimuth),
            0.0,
        ],
        dtype=np.float64,
    )
    q_new = normalize_quat_wxyz(
        quat_multiply_wxyz(q_noise, PRE_RL_INSERT_POSE_W[3:7])
    )
    target_pose_w = np.concatenate(
        [PRE_RL_INSERT_POSE_W[:3] + pos_noise, q_new],
        axis=0,
    )
    return {
        "target_eef_pose_w": [float(value) for value in target_pose_w],
        "pos_noise": [float(value) for value in pos_noise],
        "tilt_deg": float(np.rad2deg(tilt_angle)),
        "azimuth_deg": float(np.rad2deg(azimuth)),
    }


def sample_iteration_reset_poses(*, args, iteration: int) -> list[dict]:
    seed = int(args.random_seed) + 1_000_003 + int(iteration) * 1009
    rng = np.random.default_rng(seed)
    return [
        sample_pre_rl_random_pose(rng)
        for _ in range(max(1, int(args.evals_per_candidate)))
    ]


def atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def load_json(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def load_json_or_default(path: Path, default):
    path = Path(path)
    if not path.exists():
        return default
    return load_json(path)


def load_rbf_config(config_path: Path) -> tuple[dict, dict]:
    source_payload = load_json(config_path)
    source_rbf_payload = source_payload.get("rbf_admittance_compensation", source_payload)
    if not isinstance(source_rbf_payload, dict):
        raise ValueError(f"Invalid RBF config payload in {config_path}.")
    rbf_payload = ensure_rbf_arrays(source_rbf_payload)
    return source_payload, rbf_payload


def write_rbf_config(
    *,
    path: Path,
    source_payload: dict,
    rbf_payload: dict,
    weights: np.ndarray,
    metadata_updates: dict,
) -> None:
    output_payload = build_output_payload(
        source_payload=source_payload,
        source_rbf_payload=rbf_payload,
        updated_weights=np.asarray(weights, dtype=np.float64),
        metadata_updates=metadata_updates,
    )
    atomic_write_json(path, output_payload)


def build_parameter_mask(parameter_names: list[str], scope: str) -> np.ndarray:
    scope = str(scope)
    mask = np.zeros(len(parameter_names), dtype=bool)
    for idx, name in enumerate(parameter_names):
        if scope in {"all", "full_12d"}:
            mask[idx] = True
        elif scope == "core_6d":
            mask[idx] = name in CORE_PARAMETER_NAMES
        elif scope == "stiffness":
            mask[idx] = name in STIFFNESS_PARAMETER_NAMES
        elif scope == "damping":
            mask[idx] = name in DAMPING_PARAMETER_NAMES
        else:
            raise ValueError(f"Unknown parameter scope: {scope!r}")
    if not np.any(mask):
        raise ValueError(
            f"Parameter scope {scope!r} matched none of {parameter_names}."
        )
    return mask


def build_weight_mask(weights: np.ndarray, parameter_mask: np.ndarray) -> np.ndarray:
    weight_mask = np.zeros_like(weights, dtype=bool)
    weight_mask[:, np.asarray(parameter_mask, dtype=bool)] = True
    return weight_mask


def build_low_dim_direction_matrices(
    weights: np.ndarray,
    parameter_names: list[str],
    parameter_mask: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    weights = np.asarray(weights, dtype=np.float64)
    parameter_mask = np.asarray(parameter_mask, dtype=bool)
    direction_names = []
    direction_matrices = []
    for parameter_idx, use_parameter in enumerate(parameter_mask):
        if not use_parameter:
            continue
        direction = np.zeros_like(weights, dtype=np.float64)
        direction[:, parameter_idx] = 1.0
        direction_names.append(str(parameter_names[parameter_idx]))
        direction_matrices.append(direction)
    if not direction_matrices:
        raise ValueError("No low-dimensional SPSA directions were constructed.")
    return direction_names, np.stack(direction_matrices, axis=0)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        return vector.copy()
    return vector / norm


def row_bool(row: dict, key: str) -> bool:
    value = str(row.get(key, "")).strip().lower()
    if value in {"true", "yes", "y", "on"}:
        return True
    try:
        return float(value) != 0.0
    except ValueError:
        return False


def resolve_basis_selection_csv_paths(args) -> list[Path]:
    if args.basis_selection_csv_path is not None:
        return [Path(args.basis_selection_csv_path)]
    return [Path(args.result_dir) / csv_name for csv_name in CSV_FILENAMES]


def load_basis_selection_rows(csv_paths: list[Path]) -> list[dict]:
    rows = []
    for csv_path in csv_paths:
        csv_path = Path(csv_path)
        if not csv_path.exists() or csv_path.stat().st_size <= 0:
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as file_obj:
            for row in csv.DictReader(file_obj):
                row["_source_csv_path"] = str(csv_path)
                rows.append(row)
    return rows


def has_vector_columns(rows: list[dict], prefix: str, dim: int) -> bool:
    if not rows:
        return False
    first_row = rows[0]
    return all(f"{prefix}_{idx}" in first_row for idx in range(int(dim)))


def parse_contact_top_basis_indices(raw_value: str | None, *, num_basis: int) -> list[int] | None:
    if raw_value is None or not str(raw_value).strip():
        return None
    indices = []
    for part in str(raw_value).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            index = int(part)
        except ValueError as exc:
            raise ValueError(
                f"Invalid basis index {part!r} in --contact-top-basis-indices."
            ) from exc
        if index < 0 or index >= int(num_basis):
            raise ValueError(
                f"Basis index {index} is out of range [0, {int(num_basis) - 1}]."
            )
        indices.append(index)
    if not indices:
        raise ValueError("--contact-top-basis-indices did not contain any indices.")
    if len(set(indices)) != len(indices):
        raise ValueError("--contact-top-basis-indices contains duplicate indices.")
    return indices


def extract_metadata_contact_basis_indices(source_payload: dict) -> list[int]:
    metadata = source_payload.get("metadata", {})
    direction_summary = metadata.get("low_rank_direction_summary", [])
    if not isinstance(direction_summary, list):
        return []
    for item in direction_summary:
        if not isinstance(item, dict):
            continue
        if item.get("basis_group") != "contact_basis":
            continue
        indices = item.get("basis_active_indices", [])
        if isinstance(indices, list):
            return [int(index) for index in indices]
    return []


def select_contact_top_basis_indices(
    *,
    args,
    source_payload: dict,
    rbf_payload: dict,
) -> tuple[list[int], dict]:
    centers = np.asarray(rbf_payload["centers"], dtype=np.float64)
    widths = np.asarray(rbf_payload["widths"], dtype=np.float64)
    num_basis, feature_dim = centers.shape
    top_k = max(1, min(int(args.contact_top_k_basis), int(num_basis)))

    manual_indices = parse_contact_top_basis_indices(
        args.contact_top_basis_indices,
        num_basis=num_basis,
    )
    if manual_indices is not None:
        if len(manual_indices) != top_k:
            raise ValueError(
                "--contact-top-basis-indices supplied "
                f"{len(manual_indices)} indices, but --contact-top-k-basis={top_k}."
            )
        return manual_indices, {
            "selection_source": "manual",
            "top_k": int(top_k),
            "basis_indices": list(manual_indices),
        }

    csv_paths = resolve_basis_selection_csv_paths(args)
    rows = load_basis_selection_rows(csv_paths)
    if rows:
        feature_scales = rbf_payload.get("feature_scales")
        if feature_scales is not None and has_vector_columns(
            rows,
            "rbf_feature_z_raw",
            feature_dim,
        ):
            feature_matrix = build_rbf_feature_matrix(
                rows,
                feature_prefix="rbf_feature_z_raw",
                feature_dim=feature_dim,
                feature_scales=feature_scales,
            )
            feature_prefix = "rbf_feature_z_raw"
            used_feature_scales = True
        elif has_vector_columns(rows, "rbf_feature_z", feature_dim):
            feature_matrix = build_rbf_feature_matrix(
                rows,
                feature_prefix="rbf_feature_z",
                feature_dim=feature_dim,
                feature_scales=None,
            )
            feature_prefix = "rbf_feature_z"
            used_feature_scales = False
        else:
            raise ValueError(
                "Basis-selection CSV does not contain complete rbf_feature_z_raw_* "
                "or rbf_feature_z_* columns."
            )

        contact_mask = np.asarray(
            [row_bool(row, "rbf_contact_active") for row in rows],
            dtype=bool,
        )
        psi_matrix = compute_psi_matrix(
            feature_matrix,
            centers,
            widths,
            normalize_basis=True,
        )
        if np.any(contact_mask):
            basis_scores = np.mean(psi_matrix[contact_mask], axis=0)
            score_rows = "contact"
        else:
            basis_scores = np.mean(psi_matrix, axis=0)
            score_rows = "all"
        top_indices = np.argsort(basis_scores)[::-1][:top_k]
        selected_indices = [int(index) for index in top_indices.tolist()]
        return selected_indices, {
            "selection_source": "csv",
            "top_k": int(top_k),
            "basis_indices": selected_indices,
            "basis_scores": [float(basis_scores[index]) for index in selected_indices],
            "score_rows": score_rows,
            "num_rows": int(len(rows)),
            "num_contact_rows": int(np.sum(contact_mask)),
            "feature_prefix": feature_prefix,
            "used_feature_scales": bool(used_feature_scales),
            "csv_paths": [str(path) for path in csv_paths],
        }

    metadata_indices = extract_metadata_contact_basis_indices(source_payload)[:top_k]
    if len(metadata_indices) == top_k:
        return metadata_indices, {
            "selection_source": "metadata_low_rank_direction_summary",
            "top_k": int(top_k),
            "basis_indices": list(metadata_indices),
            "csv_paths_checked": [str(path) for path in csv_paths],
        }

    raise ValueError(
        "Cannot choose contact top-K basis for contact_topk_basis mode. "
        "Provide --contact-top-basis-indices, provide --basis-selection-csv-path, "
        "or use a base config whose metadata contains low_rank_direction_summary."
    )


def build_output_groups(
    parameter_names: list[str],
    parameter_mask: np.ndarray,
    output_mode: str,
) -> list[dict]:
    parameter_mask = np.asarray(parameter_mask, dtype=bool)
    output_mode = str(output_mode)
    if output_mode == "group_4d":
        group_specs = [
            ("translational_stiffness", {"kx", "ky", "kz"}),
            ("rotational_stiffness", {"krx", "kry", "krz"}),
            ("translational_damping", {"dx", "dy", "dz"}),
            ("rotational_damping", {"drx", "dry", "drz"}),
        ]
    elif output_mode == "full_12d":
        group_specs = [(str(name), {str(name)}) for name in parameter_names]
    else:
        raise ValueError(f"Unknown contact output mode: {output_mode!r}")

    groups = []
    for group_name, supported_names in group_specs:
        mask = np.asarray(
            [
                1.0 if use_parameter and name in supported_names else 0.0
                for name, use_parameter in zip(parameter_names, parameter_mask)
            ],
            dtype=np.float64,
        )
        if float(np.sum(mask)) <= 0.0:
            continue
        groups.append(
            {
                "name": group_name,
                "mask": normalize_vector(mask),
                "member_names": [
                    name
                    for name, use_parameter in zip(parameter_names, parameter_mask)
                    if use_parameter and name in supported_names
                ],
            }
        )
    return groups


def build_contact_topk_basis_direction_matrices(
    weights: np.ndarray,
    parameter_names: list[str],
    parameter_mask: np.ndarray,
    basis_indices: list[int],
    output_mode: str,
) -> tuple[list[dict], np.ndarray]:
    weights = np.asarray(weights, dtype=np.float64)
    output_groups = build_output_groups(parameter_names, parameter_mask, output_mode)
    if not output_groups:
        raise ValueError("No output groups were constructed for contact_topk_basis.")

    directions = []
    direction_matrices = []
    for basis_index in basis_indices:
        basis_vector = np.zeros(weights.shape[0], dtype=np.float64)
        basis_vector[int(basis_index)] = 1.0
        for output_group in output_groups:
            matrix = np.outer(basis_vector, output_group["mask"])
            fro_norm = float(np.linalg.norm(matrix))
            if fro_norm <= 1e-12:
                continue
            matrix = matrix / fro_norm
            directions.append(
                {
                    "name": f"basis_{int(basis_index):03d}__{output_group['name']}",
                    "basis_index": int(basis_index),
                    "output_group": output_group["name"],
                    "output_member_names": list(output_group["member_names"]),
                    "fro_norm_before_normalization": fro_norm,
                }
            )
            direction_matrices.append(matrix)

    if not direction_matrices:
        raise ValueError("No contact top-K basis SPSA directions were constructed.")
    return directions, np.stack(direction_matrices, axis=0)


def sample_spsa_perturbation(
    *,
    rng,
    weights: np.ndarray,
    weight_mask: np.ndarray,
    spsa_mode: str,
    direction_matrices: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if spsa_mode == "full_weight":
        delta = rng.choice([-1.0, 1.0], size=weights.shape)
        delta = np.where(weight_mask, delta, 0.0)
        return delta, delta
    if spsa_mode in COEFFICIENT_SPSA_MODES:
        if direction_matrices is None:
            raise ValueError(
                f"`direction_matrices` is required for {spsa_mode} SPSA."
            )
        coefficient_delta = rng.choice(
            [-1.0, 1.0],
            size=int(direction_matrices.shape[0]),
        )
        perturbation = np.tensordot(
            coefficient_delta,
            direction_matrices,
            axes=(0, 0),
        )
        perturbation = np.where(weight_mask, perturbation, 0.0)
        return perturbation, coefficient_delta
    raise ValueError(f"Unknown SPSA mode: {spsa_mode!r}")


def estimate_weight_gradient(
    *,
    objective_plus: float,
    objective_minus: float,
    ck: float,
    spsa_mode: str,
    perturbation: np.ndarray,
    coefficient_delta: np.ndarray,
    direction_matrices: np.ndarray | None,
    weight_mask: np.ndarray,
) -> np.ndarray:
    scale = (float(objective_plus) - float(objective_minus)) / (2.0 * float(ck))
    if spsa_mode == "full_weight":
        gradient = scale * perturbation
    elif spsa_mode in COEFFICIENT_SPSA_MODES:
        if direction_matrices is None:
            raise ValueError(
                f"`direction_matrices` is required for {spsa_mode} SPSA."
            )
        coefficient_gradient = scale * np.asarray(coefficient_delta, dtype=np.float64)
        gradient = np.tensordot(
            coefficient_gradient,
            direction_matrices,
            axes=(0, 0),
        )
    else:
        raise ValueError(f"Unknown SPSA mode: {spsa_mode!r}")
    return np.where(weight_mask, gradient, 0.0)


def format_command(command: list) -> str:
    return " ".join(str(item) for item in command)


def run_child_process(
    *,
    label: str,
    command: list,
    input_text: str,
    log_path: Path,
    cwd: Path,
    dry_run: bool,
    env: dict,
) -> dict:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    result = {
        "label": label,
        "log_path": str(log_path),
        "returncode": None,
        "duration_sec": None,
    }
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write("=" * 80 + "\n")
        log_file.write(f"started_at: {now_string()}\n")
        log_file.write(f"label: {label}\n")
        log_file.write(f"cwd: {cwd}\n")
        log_file.write(f"command: {format_command(command)}\n")
        log_file.write("-" * 80 + "\n")
        log_file.flush()

        if dry_run:
            log_file.write("[dry-run] child process was not executed.\n")
            returncode = 0
        else:
            process = subprocess.Popen(
                [str(item) for item in command],
                cwd=str(cwd),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            if process.stdin is not None:
                process.stdin.write(input_text)
                process.stdin.flush()
                process.stdin.close()

            assert process.stdout is not None
            for line in process.stdout:
                log_file.write(line)
                log_file.flush()
            returncode = int(process.wait())

        result["returncode"] = returncode
        result["duration_sec"] = float(time.time() - start_time)
        log_file.write("-" * 80 + "\n")
        log_file.write(f"finished_at: {now_string()}\n")
        log_file.write(f"returncode: {returncode}\n")
        log_file.write(f"duration_sec: {result['duration_sec']:.3f}\n")
        log_file.flush()
    return result


def read_rows_by_run(csv_paths: list[Path]) -> dict[str, list[dict]]:
    rows_by_run: dict[str, list[dict]] = {}
    for csv_path in csv_paths:
        csv_path = Path(csv_path)
        if not csv_path.exists() or csv_path.stat().st_size <= 0:
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as file_obj:
            for row in csv.DictReader(file_obj):
                run_id = str(row.get("run_id", "")).strip()
                if not run_id:
                    continue
                row["_source_csv_path"] = str(csv_path)
                rows_by_run.setdefault(run_id, []).append(row)

    for run_rows in rows_by_run.values():
        run_rows.sort(key=lambda row: int(row.get("step_idx", 0)))
    return rows_by_run


def compute_objective_for_runs(rows_by_run: dict[str, list[dict]], run_ids: list[str]):
    scores = []
    for run_id in run_ids:
        run_rows = rows_by_run.get(run_id, [])
        if not run_rows:
            continue
        metrics = compute_rollout_objective_metrics(
            run_rows,
            dt=FINETUNE_CONFIG["objective_dt"],
            beta_ev=FINETUNE_CONFIG["objective_beta_ev"],
            beta_dev=FINETUNE_CONFIG["objective_beta_dev"],
            alpha_force=FINETUNE_CONFIG["objective_alpha_force"],
            alpha_torque=FINETUNE_CONFIG["objective_alpha_torque"],
            ev_smoothing_alpha=FINETUNE_CONFIG["objective_ev_smoothing_alpha"],
        )
        scores.append(float(metrics["objective_score"]))
    if not scores:
        return None
    return float(np.mean(scores))


def log_contains(path: Path, marker: str) -> bool:
    try:
        return marker in Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def reset_failed_because_ros_nodes_missing(result: dict) -> bool:
    return (
        int(result.get("returncode", 0)) != 0
        and log_contains(Path(result.get("log_path", "")), MISSING_ROS_NODES_MARKER)
    )


def evaluate_candidate(
    *,
    args,
    candidate_dir: Path,
    label: str,
    eval_idx: int,
    reset_pose: dict | None,
) -> dict:
    eval_dir = candidate_dir / f"eval_{eval_idx:02d}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = [candidate_dir / csv_name for csv_name in CSV_FILENAMES]
    rows_before = read_rows_by_run(csv_paths)
    run_ids_before = set(rows_before)

    child_env = os.environ.copy()
    child_env[RBF_RESULT_DIR_ENV_VAR] = str(candidate_dir)
    child_env[RBF_APPLY_TO_CONTROL_ENV_VAR] = (
        "1" if args.enable_rbf_correction else "0"
    )
    if reset_pose is not None:
        child_env[PRE_RL_TARGET_POSE_ENV_VAR] = json.dumps(
            reset_pose["target_eef_pose_w"],
            ensure_ascii=True,
        )

    reset_result = None
    reset_results = []
    max_reset_attempts = max(1, int(args.reset_node_check_max_attempts))
    for reset_attempt_idx in range(1, max_reset_attempts + 1):
        log_name = "01_reset_pre_rl.log"
        if reset_attempt_idx > 1:
            log_name = f"01_reset_pre_rl_attempt_{reset_attempt_idx}.log"
        time.sleep(max(float(args.pre_reset_sleep_sec), 0.0))
        reset_result = run_child_process(
            label=f"{label}_eval{eval_idx:02d}_reset_attempt{reset_attempt_idx}",
            command=[args.python, "-u", args.reset_script],
            input_text=args.reset_input,
            log_path=eval_dir / log_name,
            cwd=PROJECT_ROOT,
            dry_run=args.dry_run,
            env=child_env,
        )
        reset_result["attempt_idx"] = reset_attempt_idx
        reset_result["max_attempts"] = max_reset_attempts
        reset_results.append(reset_result)
        if reset_result["returncode"] == 0:
            break
        if reset_attempt_idx >= max_reset_attempts:
            break
        time.sleep(max(float(args.reset_node_check_retry_delay_sec), 0.0))

    if reset_result is None:
        raise RuntimeError("Internal error: reset was not attempted.")
    time.sleep(max(float(args.sleep_between_steps_sec), 0.0))

    sample_result = None
    if int(reset_result["returncode"]) == 0:
        sample_result = run_child_process(
            label=f"{label}_eval{eval_idx:02d}_sample",
            command=[args.python, "-u", args.sample_script],
            input_text=args.sample_input,
            log_path=eval_dir / "02_policy_sample.log",
            cwd=PROJECT_ROOT,
            dry_run=args.dry_run,
            env=child_env,
        )

    rows_after = read_rows_by_run(csv_paths)
    new_run_ids = sorted(set(rows_after) - run_ids_before)
    objective_score = compute_objective_for_runs(rows_after, new_run_ids)
    sample_ok = sample_result is not None and int(sample_result["returncode"]) == 0
    success = (
        sample_ok
        and bool(new_run_ids)
        and log_contains(Path(sample_result["log_path"]), SUCCESS_MARKER)
    )
    objective_source = "rollout_csv"
    if objective_score is None:
        objective_score = float(args.failure_objective)
        objective_source = "failure_objective_no_valid_rollout"

    return {
        "label": label,
        "eval_idx": int(eval_idx),
        "success": bool(success),
        "objective_score": float(objective_score),
        "objective_source": objective_source,
        "new_run_ids": new_run_ids,
        "reset_returncode": int(reset_result["returncode"]),
        "reset_attempts": reset_results,
        "reset_pose": reset_pose,
        "sample_returncode": None if sample_result is None else int(sample_result["returncode"]),
    }


def evaluate_candidate_repeated(
    *,
    args,
    candidate_dir: Path,
    label: str,
    reset_poses: list[dict] | None,
) -> dict:
    results = [
        evaluate_candidate(
            args=args,
            candidate_dir=candidate_dir,
            label=label,
            eval_idx=eval_idx,
            reset_pose=(
                None if reset_poses is None else reset_poses[eval_idx - 1]
            ),
        )
        for eval_idx in range(1, int(args.evals_per_candidate) + 1)
    ]
    objective_scores = [float(item["objective_score"]) for item in results]
    success_values = [float(item["success"]) for item in results]
    return {
        "label": label,
        "objective_score": float(np.mean(objective_scores)),
        "success_rate": float(np.mean(success_values)),
        "evals": results,
    }


def append_summary(log_path: Path, row: dict) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "iteration",
        "objective_plus",
        "objective_minus",
        "success_rate_plus",
        "success_rate_minus",
        "enable_rbf_correction",
        "spsa_mode",
        "optimized_dimensions",
        "accepted_direction",
        "ak",
        "ck",
        "gradient_l2",
        "update_l2",
        "update_max_abs",
        "best_objective",
    ]
    write_header = not log_path.exists() or log_path.stat().st_size <= 0
    with log_path.open("a", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fieldnames})


def make_candidate_payload(
    *,
    args,
    source_payload: dict,
    rbf_payload: dict,
    weights: np.ndarray,
    output_path: Path,
    iteration: int,
    candidate_name: str,
    ck: float,
) -> None:
    metadata_updates = {
        "generated_by": "demo/demo_auto_train_rbf_onpolicy_spsa.py",
        "generated_at": now_string(),
        "spsa_iteration": int(iteration),
        "spsa_candidate": candidate_name,
        "spsa_mode": args.spsa_mode,
        "spsa_ck": float(ck),
        "spsa_parameter_scope": args.parameter_scope,
        "enable_rbf_correction": bool(args.enable_rbf_correction),
        "source_base_config": str(args.base_config_path),
    }
    write_rbf_config(
        path=output_path,
        source_payload=source_payload,
        rbf_payload=rbf_payload,
        weights=weights,
        metadata_updates=metadata_updates,
    )


def copy_config(src: Path, dst: Path) -> None:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def validate_resume_config(args, resume_state: dict) -> None:
    if not resume_state:
        return
    mismatches = []
    expected_values = {
        "spsa_mode": args.spsa_mode,
        "parameter_scope": args.parameter_scope,
        "enable_rbf_correction": bool(args.enable_rbf_correction),
        "contact_output_mode": args.contact_output_mode,
    }
    for key, expected_value in expected_values.items():
        if key in resume_state and resume_state.get(key) != expected_value:
            mismatches.append(
                f"{key}: state={resume_state.get(key)!r}, current={expected_value!r}"
            )
    if mismatches:
        raise RuntimeError(
            "Existing SPSA state was created with different run settings. "
            "Use --fresh or a different --spsa-dir to start a separate run. "
            f"Mismatches: {', '.join(mismatches)}"
        )


def main():
    args = parse_args()
    resolve_paths(args)
    args.spsa_dir.mkdir(parents=True, exist_ok=True)

    start_config_path = args.base_config_path
    if args.latest_config_path.exists() and not args.fresh:
        start_config_path = args.latest_config_path
    resume_state = load_json_or_default(args.state_path, {}) if not args.fresh else {}
    validate_resume_config(args, resume_state)
    source_payload, rbf_payload = load_rbf_config(start_config_path)
    current_weights = np.asarray(rbf_payload["weights"], dtype=np.float64)
    parameter_names = list(rbf_payload["parameter_names"])
    parameter_mask = build_parameter_mask(parameter_names, args.parameter_scope)
    weight_mask = build_weight_mask(current_weights, parameter_mask)
    spsa_direction_names = []
    spsa_direction_summary = []
    spsa_direction_matrices = None
    contact_basis_selection = None
    if args.spsa_mode == "low_dim":
        spsa_direction_names, spsa_direction_matrices = (
            build_low_dim_direction_matrices(
                current_weights,
                parameter_names,
                parameter_mask,
            )
        )
        spsa_direction_summary = [
            {
                "name": name,
                "basis_group": "all_basis",
                "output_group": name,
            }
            for name in spsa_direction_names
        ]
        optimized_dimension_count = len(spsa_direction_names)
    elif args.spsa_mode == "contact_topk_basis":
        contact_top_basis_indices, contact_basis_selection = (
            select_contact_top_basis_indices(
                args=args,
                source_payload=source_payload,
                rbf_payload=rbf_payload,
            )
        )
        spsa_direction_summary, spsa_direction_matrices = (
            build_contact_topk_basis_direction_matrices(
                current_weights,
                parameter_names,
                parameter_mask,
                contact_top_basis_indices,
                args.contact_output_mode,
            )
        )
        spsa_direction_names = [
            str(item["name"]) for item in spsa_direction_summary
        ]
        optimized_dimension_count = len(spsa_direction_names)
    else:
        optimized_dimension_count = int(np.sum(weight_mask))

    if resume_state:
        state_basis_indices = resume_state.get("contact_top_basis_indices")
        current_basis_indices = (
            None
            if contact_basis_selection is None
            else list(contact_basis_selection.get("basis_indices", []))
        )
        state_contact_output_mode = resume_state.get("contact_output_mode")
        if state_basis_indices is not None and state_basis_indices != current_basis_indices:
            raise RuntimeError(
                "Existing SPSA state used different contact top-K basis indices. "
                "Use --fresh or a different --spsa-dir to start a separate run. "
                f"State={state_basis_indices!r}, current={current_basis_indices!r}"
            )
        if (
            state_contact_output_mode is not None
            and state_contact_output_mode != args.contact_output_mode
        ):
            raise RuntimeError(
                "Existing SPSA state used a different contact output mode. "
                "Use --fresh or a different --spsa-dir to start a separate run. "
                f"State={state_contact_output_mode!r}, "
                f"current={args.contact_output_mode!r}"
            )

    resume_best_objective = resume_state.get("best_objective", float("inf"))
    best_objective = (
        float("inf") if resume_best_objective is None else float(resume_best_objective)
    )
    best_config_path = None
    if args.best_config_path.exists() and not args.fresh:
        best_config_path = args.best_config_path
    start_iteration = 1
    if resume_state:
        start_iteration = int(resume_state.get("iteration", 0)) + 1

    print(f"base_config={start_config_path}")
    print(f"spsa_dir={args.spsa_dir}")
    print(f"summary_log={args.summary_log_path}")
    print(f"latest_config={args.latest_config_path}")
    print(f"best_config={args.best_config_path}")
    print(f"enable_rbf_correction={args.enable_rbf_correction}")
    print(f"reset_node_check_max_attempts={args.reset_node_check_max_attempts}")
    print(f"reset_node_check_retry_delay_sec={args.reset_node_check_retry_delay_sec}")
    print(
        f"spsa_mode={args.spsa_mode} | "
        f"parameter_scope={args.parameter_scope} | "
        f"contact_output_mode={args.contact_output_mode} | "
        f"optimized_dimensions={optimized_dimension_count} | "
        f"selected_weight_entries={int(np.sum(weight_mask))}"
    )
    if contact_basis_selection is not None:
        print(
            "contact_top_basis_indices="
            f"{contact_basis_selection['basis_indices']} "
            f"(source={contact_basis_selection['selection_source']})"
        )
    if spsa_direction_names:
        print(f"spsa_directions={spsa_direction_names}")

    if start_iteration > int(args.max_iterations):
        print(
            f"SPSA already reached max_iterations: "
            f"{start_iteration - 1}/{args.max_iterations}"
        )
        return

    for iteration in range(start_iteration, int(args.max_iterations) + 1):
        rng = np.random.default_rng(int(args.random_seed) + int(iteration))
        ak = float(args.learning_rate) / (
            float(iteration) + float(args.stability_constant)
        ) ** float(args.alpha)
        ck = float(args.perturbation_scale) / float(iteration) ** float(args.gamma)

        perturbation, coefficient_delta = sample_spsa_perturbation(
            rng=rng,
            weights=current_weights,
            weight_mask=weight_mask,
            spsa_mode=args.spsa_mode,
            direction_matrices=spsa_direction_matrices,
        )
        plus_weights = current_weights + ck * perturbation
        minus_weights = current_weights - ck * perturbation

        iter_dir = args.spsa_dir / f"iter_{iteration:04d}"
        plus_dir = iter_dir / "plus"
        minus_dir = iter_dir / "minus"
        plus_config_path = plus_dir / CONFIG_FILENAME
        minus_config_path = minus_dir / CONFIG_FILENAME

        make_candidate_payload(
            args=args,
            source_payload=source_payload,
            rbf_payload=rbf_payload,
            weights=plus_weights,
            output_path=plus_config_path,
            iteration=iteration,
            candidate_name="plus",
            ck=ck,
        )
        make_candidate_payload(
            args=args,
            source_payload=source_payload,
            rbf_payload=rbf_payload,
            weights=minus_weights,
            output_path=minus_config_path,
            iteration=iteration,
            candidate_name="minus",
            ck=ck,
        )

        reset_poses = sample_iteration_reset_poses(args=args, iteration=iteration)
        reset_pose_path = iter_dir / "paired_reset_poses.json"
        atomic_write_json(
            reset_pose_path,
            {
                "iteration": int(iteration),
                "env_var": PRE_RL_TARGET_POSE_ENV_VAR,
                "pairing": "plus/minus share the same reset pose for each eval_idx",
                "reset_poses": reset_poses,
            },
        )
        print(
            f"iter {iteration}: paired_reset_poses="
            f"{[item['target_eef_pose_w'][:3] for item in reset_poses]}"
        )

        plus_eval = evaluate_candidate_repeated(
            args=args,
            candidate_dir=plus_dir,
            label=f"iter{iteration:04d}_plus",
            reset_poses=reset_poses,
        )
        minus_eval = evaluate_candidate_repeated(
            args=args,
            candidate_dir=minus_dir,
            label=f"iter{iteration:04d}_minus",
            reset_poses=reset_poses,
        )

        objective_plus = float(plus_eval["objective_score"])
        objective_minus = float(minus_eval["objective_score"])
        gradient_estimate = estimate_weight_gradient(
            objective_plus=objective_plus,
            objective_minus=objective_minus,
            ck=ck,
            spsa_mode=args.spsa_mode,
            perturbation=perturbation,
            coefficient_delta=coefficient_delta,
            direction_matrices=spsa_direction_matrices,
            weight_mask=weight_mask,
        )

        raw_update = -ak * gradient_estimate
        max_abs_update = float(args.max_abs_weight_update)
        clipped_update = np.clip(raw_update, -max_abs_update, max_abs_update)
        clipped_update = np.where(weight_mask, clipped_update, 0.0)
        current_weights = current_weights + clipped_update

        update_metadata = {
            "generated_by": "demo/demo_auto_train_rbf_onpolicy_spsa.py",
            "generated_at": now_string(),
            "spsa_iteration": int(iteration),
            "spsa_candidate": "latest_update",
            "spsa_mode": args.spsa_mode,
            "spsa_ak": ak,
            "spsa_ck": ck,
            "spsa_objective_plus": objective_plus,
            "spsa_objective_minus": objective_minus,
            "spsa_parameter_scope": args.parameter_scope,
            "contact_output_mode": args.contact_output_mode,
            "spsa_optimized_dimensions": int(optimized_dimension_count),
            "spsa_direction_names": list(spsa_direction_names),
            "spsa_direction_summary": list(spsa_direction_summary),
            "contact_basis_selection": contact_basis_selection,
            "paired_reset_poses": reset_poses,
            "enable_rbf_correction": bool(args.enable_rbf_correction),
            "source_base_config": str(args.base_config_path),
        }
        write_rbf_config(
            path=args.latest_config_path,
            source_payload=source_payload,
            rbf_payload=rbf_payload,
            weights=current_weights,
            metadata_updates=update_metadata,
        )
        copy_config(args.latest_config_path, iter_dir / "latest_update" / CONFIG_FILENAME)

        accepted_direction = "plus" if objective_plus <= objective_minus else "minus"
        candidate_objective = min(objective_plus, objective_minus)
        candidate_config_path = plus_config_path if accepted_direction == "plus" else minus_config_path
        if candidate_objective < best_objective:
            best_objective = candidate_objective
            best_config_path = args.best_config_path
            copy_config(candidate_config_path, args.best_config_path)

        state = {
            "updated_at": now_string(),
            "iteration": int(iteration),
            "latest_config_path": str(args.latest_config_path),
            "best_config_path": None if best_config_path is None else str(best_config_path),
            "best_objective": None if not np.isfinite(best_objective) else float(best_objective),
            "spsa_mode": args.spsa_mode,
            "optimized_dimensions": int(optimized_dimension_count),
            "spsa_direction_names": list(spsa_direction_names),
            "spsa_direction_summary": list(spsa_direction_summary),
            "contact_top_basis_indices": (
                None
                if contact_basis_selection is None
                else list(contact_basis_selection.get("basis_indices", []))
            ),
            "contact_output_mode": args.contact_output_mode,
            "contact_basis_selection": contact_basis_selection,
            "parameter_scope": args.parameter_scope,
            "parameter_names": parameter_names,
            "enable_rbf_correction": bool(args.enable_rbf_correction),
            "reset_node_check_max_attempts": int(args.reset_node_check_max_attempts),
            "reset_node_check_retry_delay_sec": float(
                args.reset_node_check_retry_delay_sec
            ),
            "last_paired_reset_poses": reset_poses,
            "base_config_path": str(args.base_config_path),
            "start_config_path": str(start_config_path),
        }
        atomic_write_json(args.state_path, state)

        row = {
            "iteration": int(iteration),
            "objective_plus": format_objective(objective_plus),
            "objective_minus": format_objective(objective_minus),
            "success_rate_plus": f"{float(plus_eval['success_rate']):.3f}",
            "success_rate_minus": f"{float(minus_eval['success_rate']):.3f}",
            "enable_rbf_correction": int(bool(args.enable_rbf_correction)),
            "spsa_mode": args.spsa_mode,
            "optimized_dimensions": int(optimized_dimension_count),
            "accepted_direction": accepted_direction,
            "ak": f"{ak:.8f}",
            "ck": f"{ck:.8f}",
            "gradient_l2": f"{float(np.linalg.norm(gradient_estimate)):.8f}",
            "update_l2": f"{float(np.linalg.norm(clipped_update)):.8f}",
            "update_max_abs": f"{float(np.max(np.abs(clipped_update))):.8f}",
            "best_objective": format_objective(best_objective),
        }
        append_summary(args.summary_log_path, row)
        print(
            f"iter {iteration}/{args.max_iterations} | "
            f"J+={format_objective(objective_plus)} "
            f"J-={format_objective(objective_minus)} | "
            f"success+={float(plus_eval['success_rate']):.2f} "
            f"success-={float(minus_eval['success_rate']):.2f} | "
            f"best={format_objective(best_objective)} | "
            f"update_max={float(np.max(np.abs(clipped_update))):.6f}"
        )


if __name__ == "__main__":
    main()
