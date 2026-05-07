import argparse
import copy
import contextlib
import csv
import io
import json
import queue
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy

import demo_reset_pre_rl as reset_demo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import finetune_rbf_weights_onpolicy_paper as finetune_paper  # noqa: E402
from rbf_weight_fitting_common import (  # noqa: E402
    build_output_payload,
    ensure_rbf_arrays,
)


DEFAULT_RBF_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_paper_1"
DEFAULT_AUTO_DIR = DEFAULT_RBF_RESULT_DIR / "auto_run_paper"
DEFAULT_BASE_CONFIG_FILENAMES = (
    "rbf_weight_onpolicy_next.json",
    "rbf_weight_init_supervised.json",
    "rbf_cluster_config.json",
)
CONFIG_FILENAME = "rbf_weight_onpolicy_next.json"

DEFAULT_MAX_UPDATES = 30  # 最多执行多少次 RBF 权重更新。
DEFAULT_ROLLOUTS_PER_UPDATE = 8  # 每次更新前采集多少个 reset+rollout 回合。
DEFAULT_TARGET_OBJECTIVE_MEAN = 2.0  # 最新更新批次平均 objective 小于等于该值时提前停止。
DEFAULT_ENABLE_RBF_CORRECTION = True  # 采样时是否真的将 RBF 补偿应用到导纳参数。
DEFAULT_RBF_USE_FEATURE_NORMALIZATION = True  # 是否使用 feature_scales 对 RBF 输入特征归一化。
DEFAULT_PARAMETER_SCOPE = "full_12d"  # paper 版固定使用 12 维导纳残差输出。
DEFAULT_FAILURE_OBJECTIVE = 1.0e2  # rollout 没有有效 objective 时使用的惩罚分数。
DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY = 50.0  # 因力/力矩过大停止时额外加入 objective 的惩罚。
DEFAULT_RANDOM_SEED = 7  # 随机 reset pose 使用的基础随机种子。

DEFAULT_MIN_NEW_ROWS_TO_UPDATE = 5  # 允许 finetune 的最少新增 CSV 行数。
DEFAULT_MIN_NEW_CONTACT_ROWS_TO_UPDATE = 1200  # 允许 finetune 的最少新增接触样本行数。
DEFAULT_MIN_NEW_RUNS_TO_UPDATE = 10  # 允许 finetune 的最少新增 run_id 数量。
DEFAULT_PRE_RESET_SLEEP_SEC = 2.0  # 每次 reset 前等待的秒数。
DEFAULT_SLEEP_BETWEEN_STEPS_SEC = 1.0  # reset 完成到 rollout 开始之间等待的秒数。
DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS = 2  # reset 失败时最多重试次数。
DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC = 5.0  # reset 重试之间等待的秒数。
CSV_FILENAMES = ("rbf_input_samples.csv", "rbf_input_samples_shadow.csv")
DEFAULT_RBF_FEATURE_DIM = 12
DEFAULT_RBF_FEATURE_SCALES_P95 = [
    18.205447,
    3.226394,
    17.330972,
    0.670822,
    3.043148,
    0.540635,
    0.024684,
    0.008240,
    0.023904,
    0.014084,
    0.019249,
    0.023050,
]
DEFAULT_RBF_NUM_BASIS = 32
DEFAULT_RBF_ALL_PARAMETER_NAMES = [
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
DEFAULT_RBF_CORE_PARAMETER_NAMES = ["kx", "ky", "krz", "dx", "dy", "drz"]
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
rollout_demo = None


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run in-process paper-version RBF on-policy training. The runner "
            "keeps one RLEnv/RL policy instance alive, alternates reset/rollout "
            "data collection with tools/finetune_rbf_weights_onpolicy_paper.py, "
            "and hot-loads each new W into the existing environment."
        )
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RBF_RESULT_DIR)
    parser.add_argument("--auto-dir", type=Path, default=DEFAULT_AUTO_DIR)
    parser.add_argument(
        "--base-config-path",
        type=Path,
        default=None,
        help=(
            "Initial RBF config. Defaults to result-dir/rbf_weight_onpolicy_next.json, "
            "then rbf_weight_init_supervised.json, then rbf_cluster_config.json."
        ),
    )
    parser.add_argument("--max-updates", type=int, default=DEFAULT_MAX_UPDATES)
    parser.add_argument(
        "--rollouts-per-update",
        type=int,
        default=DEFAULT_ROLLOUTS_PER_UPDATE,
        help="How many reset+rollout episodes to collect before each paper finetune.",
    )
    parser.add_argument(
        "--target-objective-mean",
        type=float,
        default=DEFAULT_TARGET_OBJECTIVE_MEAN,
        help="Stop after an update when the latest batch mean objective is <= this value.",
    )
    parser.add_argument(
        "--enable-rbf-correction",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_RBF_CORRECTION,
        help="Apply the current RBF correction during rollouts.",
    )
    parser.add_argument(
        "--rbf-use-feature-normalization",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_RBF_USE_FEATURE_NORMALIZATION,
    )
    parser.add_argument(
        "--min-new-rows-to-update",
        type=int,
        default=DEFAULT_MIN_NEW_ROWS_TO_UPDATE,
    )
    parser.add_argument(
        "--min-new-contact-rows-to-update",
        type=int,
        default=DEFAULT_MIN_NEW_CONTACT_ROWS_TO_UPDATE,
    )
    parser.add_argument(
        "--min-new-runs-to-update",
        type=int,
        default=DEFAULT_MIN_NEW_RUNS_TO_UPDATE,
    )
    parser.add_argument("--ridge-alpha", type=float, default=finetune_paper.config["ridge_alpha"])
    parser.add_argument("--prior-alpha", type=float, default=finetune_paper.config["prior_alpha"])
    parser.add_argument("--max-weight-step", type=float, default=finetune_paper.config["max_weight_step"])
    parser.add_argument(
        "--max-stiffness-weight-step",
        type=float,
        default=finetune_paper.config["max_stiffness_weight_step"],
    )
    parser.add_argument(
        "--max-damping-weight-step",
        type=float,
        default=finetune_paper.config["max_damping_weight_step"],
    )
    for option_name, config_key, help_text in [
        ("--k-kf", "k_kf", "Per-axis force gain for stiffness reduction targets."),
        ("--k-kv", "k_kv", "Per-axis velocity-error gain for stiffness reduction targets."),
        ("--k-df", "k_df", "Per-axis force gain for damping increase targets."),
        ("--k-dv", "k_dv", "Per-axis velocity-error gain for damping increase targets."),
        ("--k-rho-f", "k_rho_f", "Per-axis force gain for output-wise regression weights."),
        ("--k-rho-v", "k_rho_v", "Per-axis velocity-error gain for output-wise regression weights."),
        ("--delta-K-max", "delta_K_max", "Per-axis maximum absolute stiffness residual target."),
        ("--delta-D-max", "delta_D_max", "Per-axis maximum damping residual target."),
        ("--rho-max", "rho_max", "Per-axis maximum regression weight."),
    ]:
        parser.add_argument(
            option_name,
            nargs="+",
            type=float,
            default=finetune_paper.config[config_key],
            help=help_text,
        )
    parser.add_argument(
        "--failure-objective",
        type=float,
        default=DEFAULT_FAILURE_OBJECTIVE,
        help="Objective assigned when no valid rollout objective can be computed.",
    )
    parser.add_argument(
        "--wrench-limit-objective-penalty",
        type=float,
        default=DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY,
    )
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--pre-reset-sleep-sec", type=float, default=DEFAULT_PRE_RESET_SLEEP_SEC)
    parser.add_argument(
        "--sleep-between-steps-sec",
        type=float,
        default=DEFAULT_SLEEP_BETWEEN_STEPS_SEC,
    )
    parser.add_argument(
        "--reset-node-check-max-attempts",
        type=int,
        default=DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS,
    )
    parser.add_argument(
        "--reset-node-check-retry-delay-sec",
        type=float,
        default=DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC,
    )
    parser.add_argument(
        "--require-apply-to-control",
        action="store_true",
        help="Only consume rollout runs logged with rbf_apply_to_control=True in finetune.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start from base config and reset paper auto/finetune state.",
    )
    parser.add_argument(
        "--keep-going-on-rollout-failure",
        action="store_true",
        help="Continue collecting the remaining rollouts in an update after a rollout fails.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Create logs/config paths without moving the robot or running finetune.",
    )
    return parser.parse_args()


def resolve_paths(args) -> None:
    args.result_dir = Path(args.result_dir)
    if Path(args.auto_dir) == DEFAULT_AUTO_DIR:
        args.auto_dir = args.result_dir / "auto_run_paper"
    else:
        args.auto_dir = Path(args.auto_dir)
    args.latest_dir = args.auto_dir / "latest"
    args.latest_config_path = args.latest_dir / CONFIG_FILENAME
    args.state_path = args.auto_dir / "paper_auto_state.json"
    args.summary_log_path = args.auto_dir / "paper_auto_summary.csv"
    args.finetune_state_path = args.result_dir / "rbf_weight_onpolicy_state.json"
    args.finetune_output_path = args.result_dir / CONFIG_FILENAME
    args.finetune_log_path = args.result_dir / "finetune_rbf_weights_onpolicy_paper.log"
    args.csv_path = args.result_dir / "rbf_input_samples.csv"
    args.base_config_path = resolve_base_config_path(args)
    args.parameter_scope = DEFAULT_PARAMETER_SCOPE


def resolve_base_config_path(args) -> Path | None:
    if args.base_config_path is not None:
        explicit_path = Path(args.base_config_path)
        if explicit_path.exists():
            return explicit_path
        print(
            f"[warn] base config not found: {explicit_path}; "
            "falling back to default search chain."
        )

    for candidate_name in DEFAULT_BASE_CONFIG_FILENAMES:
        candidate_path = Path(args.result_dir) / candidate_name
        if candidate_path.exists():
            return candidate_path
    return None


def format_config_source(config_path: Path | None) -> str:
    if config_path is None:
        return "builtin_default_rbf_config"
    return str(config_path)


def atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def load_json_or_default(path: Path, default):
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def copy_if_exists(src: Path, dst: Path) -> bool:
    src = Path(src)
    if not src.exists():
        return False
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def write_summary_row(path: Path, row: dict) -> None:
    fieldnames = [
        "update",
        "rollouts",
        "new_run_ids",
        "objective_mean_before_update",
        "objective_mean_after_update",
        "finetune_status",
        "delta_weight_l2_norm",
        "max_abs_weight_step",
        "failure_reasons",
        "latest_config_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size <= 0
    with path.open("a", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fieldnames})


def load_rollout_demo():
    global rollout_demo
    if rollout_demo is None:
        import demo_rl_policy_run_rbf_comp2 as loaded_rollout_demo

        rollout_demo = loaded_rollout_demo
    return rollout_demo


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
    eval_count = int(getattr(args, "evals_per_candidate", args.rollouts_per_update))
    return [sample_pre_rl_random_pose(rng) for _ in range(max(1, eval_count))]


def load_json(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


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
        metrics = finetune_paper.compute_rollout_objective_metrics(
            run_rows,
            dt=finetune_paper.config["objective_dt"],
            beta_ev=finetune_paper.config["objective_beta_ev"],
            beta_dev=finetune_paper.config["objective_beta_dev"],
            alpha_force=finetune_paper.config["objective_alpha_force"],
            alpha_torque=finetune_paper.config["objective_alpha_torque"],
            ev_smoothing_alpha=finetune_paper.config["objective_ev_smoothing_alpha"],
        )
        scores.append(float(metrics["objective_score"]))
    if not scores:
        return None
    return float(np.mean(scores))


def copy_config(src: Path, dst: Path) -> None:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def infer_rbf_feature_dim(rbf_config: dict) -> int:
    centers = np.asarray(rbf_config.get("centers", []), dtype=np.float64)
    if centers.size > 0:
        if centers.ndim == 1:
            return int(centers.size)
        return int(centers.reshape(centers.shape[0], -1).shape[1])

    widths = np.asarray(rbf_config.get("widths", []), dtype=np.float64)
    if widths.size > 0:
        if widths.ndim == 1:
            return int(widths.size)
        return int(widths.reshape(widths.shape[0], -1).shape[1])

    return int(DEFAULT_RBF_FEATURE_DIM)


def build_default_feature_scales(feature_dim: int, *, use_feature_normalization: bool) -> list[float]:
    feature_dim = int(feature_dim)
    if not bool(use_feature_normalization):
        return [1.0] * feature_dim
    base_scales = list(DEFAULT_RBF_FEATURE_SCALES_P95)
    if len(base_scales) < feature_dim:
        base_scales.extend([1.0] * (feature_dim - len(base_scales)))
    return [float(value) for value in base_scales[:feature_dim]]


def apply_rbf_json_defaults(rbf_config: dict, *, use_feature_normalization: bool) -> dict:
    rbf_config = dict(rbf_config)
    feature_dim = infer_rbf_feature_dim(rbf_config)

    if bool(use_feature_normalization):
        raw_scales = rbf_config.get("feature_scales", None)
        needs_default_scales = raw_scales is None
        if raw_scales is not None:
            try:
                scales = np.asarray(raw_scales, dtype=np.float64).reshape(-1)
                needs_default_scales = (
                    scales.size != feature_dim
                    or np.any(~np.isfinite(scales))
                    or np.any(scales <= 0.0)
                )
            except (TypeError, ValueError):
                needs_default_scales = True
        if needs_default_scales:
            rbf_config["feature_scales"] = build_default_feature_scales(
                feature_dim,
                use_feature_normalization=True,
            )
    else:
        rbf_config["feature_scales"] = build_default_feature_scales(
            feature_dim,
            use_feature_normalization=False,
        )

    rbf_config["use_feature_normalization"] = bool(use_feature_normalization)
    return rbf_config


def default_rbf_parameter_names(parameter_scope: str) -> list[str]:
    if str(parameter_scope) == "core_6d":
        return list(DEFAULT_RBF_CORE_PARAMETER_NAMES)
    return list(DEFAULT_RBF_ALL_PARAMETER_NAMES)


def build_builtin_default_rbf_config(args) -> dict:
    feature_dim = int(DEFAULT_RBF_FEATURE_DIM)
    num_basis = int(DEFAULT_RBF_NUM_BASIS)
    parameter_names = default_rbf_parameter_names(args.parameter_scope)

    centers = np.zeros((num_basis, feature_dim), dtype=np.float64)
    for basis_idx in range(1, num_basis):
        feature_idx = (basis_idx - 1) % feature_dim
        level = 0.5 + 0.25 * ((basis_idx - 1) // feature_dim)
        centers[basis_idx, feature_idx] = level

    base_widths = np.asarray(
        [
            0.60,
            0.60,
            0.60,
            0.50,
            0.50,
            0.50,
            0.40,
            0.40,
            0.40,
            0.40,
            0.40,
            0.40,
        ],
        dtype=np.float64,
    )
    widths = np.tile(base_widths.reshape(1, -1), (num_basis, 1))
    weights = np.zeros((num_basis, len(parameter_names)), dtype=np.float64)

    rbf_config = {
        "enabled": True,
        "apply_to_control": bool(args.enable_rbf_correction),
        "feature_mode": "expanded_wrench_velocity_error_12d",
        "parameter_names": parameter_names,
        "normalize_basis": True,
        "regress_to_nominal_when_inactive": False,
        "residual_mode": "direct_nominal_plus_rbf",
        "centers": centers.tolist(),
        "widths": widths.tolist(),
        "weights": weights.tolist(),
    }
    return apply_rbf_json_defaults(
        rbf_config,
        use_feature_normalization=args.rbf_use_feature_normalization,
    )


def load_start_rbf_config(
    args,
    start_config_path: Path | None,
) -> tuple[dict, dict]:
    if start_config_path is not None and Path(start_config_path).exists():
        return load_rbf_config(start_config_path)

    rbf_config = build_builtin_default_rbf_config(args)
    source_payload = {
        "rbf_admittance_compensation": rbf_config,
        "metadata": {
            "generated_by": "demo/demo_auto_run_rbf_onpolicy_paper.py",
            "generated_at": now_string(),
            "source": "builtin_default_rbf_config",
            "fallback_reason": (
                "No base RBF config was found in "
                + ", ".join(DEFAULT_BASE_CONFIG_FILENAMES)
            ),
            "low_rank_direction_summary": [
                {
                    "name": "builtin_default_contact_basis_order",
                    "basis_group": "contact_basis",
                    "basis_active_indices": list(range(int(DEFAULT_RBF_NUM_BASIS))),
                }
            ],
        },
    }
    return source_payload, ensure_rbf_arrays(rbf_config)


def candidate_csv_paths(candidate_dir: Path) -> list[Path]:
    return [Path(candidate_dir) / csv_name for csv_name in CSV_FILENAMES]


def resolve_candidate_csv_path(candidate_dir: Path, *, apply_to_control: bool) -> Path:
    rollout = load_rollout_demo()
    stem = rollout.RBF_INPUT_CSV_STEM
    if not bool(apply_to_control):
        stem = f"{stem}{rollout.RBF_SHADOW_CSV_SUFFIX}"
    return Path(candidate_dir) / f"{stem}.csv"


def build_runtime_env_config(
    args,
    start_config_path: Path | None,
) -> tuple[dict, Path | None]:
    rollout = load_rollout_demo()
    total_steps = rollout.compute_total_steps(
        rollout.RUN_DURATION_SEC,
        rollout.POLICY_PERIOD_SEC,
    )
    env_config = copy.deepcopy(rollout.ENV_CONFIG)
    env_config["step_max"] = max(int(env_config.get("step_max", 0)), total_steps)
    config_paths = [] if start_config_path is None else [start_config_path]
    loaded_rbf_config, loaded_rbf_config_path = rollout.load_rbf_cluster_config(
        config_paths=config_paths,
        default_rbf_config=env_config["rbf_admittance_compensation"],
    )
    loaded_rbf_config = apply_rbf_json_defaults(
        loaded_rbf_config,
        use_feature_normalization=args.rbf_use_feature_normalization,
    )
    loaded_rbf_config["apply_to_control"] = bool(args.enable_rbf_correction)
    env_config["rbf_admittance_compensation"] = loaded_rbf_config
    env_config["rbf_config_paths"] = []
    env_config["rbf_cluster_config_path"] = ""
    return env_config, loaded_rbf_config_path


def set_env_rbf_weights(env, weights: np.ndarray, *, apply_to_control: bool) -> None:
    compensator = env.rbf_admittance_compensator
    weights = np.asarray(weights, dtype=np.float64)
    expected_shape = (int(compensator.num_basis), int(compensator.parameter_dim))
    if weights.shape != expected_shape:
        weights = weights.reshape(expected_shape)
    compensator.weights = weights.copy()
    compensator.apply_to_control = bool(apply_to_control)
    compensator.reset(nominal_k=env.default_kd, nominal_d=env.default_dd)


def run_quiet_motion(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def run_pre_rl_reset_once(env, *, reset_pose: dict) -> None:
    reset_demo._reset_env(
        env,
        reset_joint_pose=False,
        reset_gripper=False,
        timeout_sec=reset_demo.RESET_MOTION_TIMEOUT_SEC,
    )
    above_pose_w = np.array(
        [
            0.0455,
            -0.682,
            -0.136 - 0.02,
            0.64085638,
            0.29883624,
            0.64085638,
            -0.29883624,
        ],
        dtype=np.float64,
    )
    run_quiet_motion(reset_demo._move_arm_to_eef_pose_world, env, above_pose_w)
    run_quiet_motion(
        reset_demo._move_arm_to_eef_pose_world,
        env,
        np.asarray(reset_pose["target_eef_pose_w"], dtype=np.float64),
    )
    env.reset(
        reset_joint_pose=False,
        reset_gripper=False,
        capture_wrench_bias=True,
        timeout_sec=reset_demo.RESET_MOTION_TIMEOUT_SEC,
    )


def run_pre_rl_reset_with_retry(
    *,
    args,
    env,
    label: str,
    eval_idx: int,
    reset_pose: dict,
) -> tuple[dict, list[dict]]:
    reset_results = []
    max_reset_attempts = max(1, int(args.reset_node_check_max_attempts))
    final_result = None
    for reset_attempt_idx in range(1, max_reset_attempts + 1):
        time.sleep(max(float(args.pre_reset_sleep_sec), 0.0))
        start_time = time.time()
        result = {
            "label": f"{label}_eval{eval_idx:02d}_reset_attempt{reset_attempt_idx}",
            "attempt_idx": int(reset_attempt_idx),
            "max_attempts": int(max_reset_attempts),
            "returncode": 0,
            "duration_sec": None,
            "error": None,
        }
        try:
            run_pre_rl_reset_once(env, reset_pose=reset_pose)
        except Exception as exc:  # noqa: BLE001 - keep the auto-run alive for retry.
            result["returncode"] = 1
            result["error"] = repr(exc)
            print(f"[{result['label']}] reset failed: {result['error']}")
        result["duration_sec"] = float(time.time() - start_time)
        reset_results.append(result)
        final_result = result
        if int(result["returncode"]) == 0:
            break
        if reset_attempt_idx < max_reset_attempts:
            time.sleep(max(float(args.reset_node_check_retry_delay_sec), 0.0))

    if final_result is None:
        raise RuntimeError("Internal error: reset was not attempted.")
    return final_result, reset_results


def format_reset_failure(reset_result: dict, reset_results: list[dict]) -> str:
    attempts = reset_results or []
    errors = [
        str(item.get("error"))
        for item in attempts
        if item.get("error") is not None
    ]
    if errors:
        return errors[-1]
    return f"returncode={reset_result.get('returncode')}"


def sample_hit_wrench_limit(sample_result: dict | None) -> bool:
    if not sample_result:
        return False
    stop_reason = str(sample_result.get("stop_reason", ""))
    return "wrench_limit_stop" in stop_reason


def run_policy_rollout_in_process(
    *,
    args,
    env,
    policy,
    candidate_dir: Path,
    label: str,
    eval_idx: int,
) -> dict:
    rollout = load_rollout_demo()
    total_steps = rollout.compute_total_steps(
        rollout.RUN_DURATION_SEC,
        rollout.POLICY_PERIOD_SEC,
    )
    rbf_csv_path = resolve_candidate_csv_path(
        candidate_dir,
        apply_to_control=args.enable_rbf_correction,
    )
    run_id = (
        f"{time.strftime('%Y%m%d_%H%M%S')}_"
        f"{int(time.time_ns() % 1_000_000_000):09d}"
    )
    csv_logger = rollout.RBFInputCsvLogger(
        rbf_csv_path,
        run_id=run_id,
        total_steps=total_steps,
    )
    result_queue = queue.Queue()
    stop_event = threading.Event()
    rbf_range_tracker = rollout.VectorRangeTracker()
    worker_error = None
    success = False
    stop_reason = ""
    step_count = 0
    start_time = time.time()

    try:
        env.start_servo(sync_from_robot=True)
        env.set_target_velocity(np.zeros(6, dtype=float))
        worker = threading.Thread(
            target=env.run_async_policy_loop,
            kwargs={
                "policy": policy,
                "total_steps": total_steps,
                "if_change_k": rollout.IF_CHANGE_K,
                "policy_period_sec": rollout.POLICY_PERIOD_SEC,
                "result_queue": result_queue,
                "stop_event": stop_event,
            },
            name=f"{label}_eval{eval_idx:02d}_policy_loop",
            daemon=True,
        )
        worker.start()
        should_stop = False
        while worker.is_alive() or not result_queue.empty():
            try:
                message = result_queue.get(timeout=rollout.ASYNC_STATUS_POLL_SEC)
            except queue.Empty:
                continue

            message_type = message["type"]
            if message_type == "step":
                step_idx = int(message["step_idx"])
                step_count = max(step_count, step_idx)
                done = bool(message["done"])
                step_info = rollout.build_real_step_info(
                    info=message["info"],
                    done=done,
                    vise_pose_w=rollout.ENV_CONFIG["vise_pose_w"],
                    action_info=message.get("action_info"),
                    obs=message.get("obs"),
                )
                rollout.update_rbf_range_tracker(rbf_range_tracker, step_info)
                csv_logger.log_step(
                    step_idx=step_idx,
                    step_info=step_info,
                    done=done,
                )
                if done:
                    success = bool(step_info.get("vise_eef_world_pos_stop", False))
                    stop_reason = rollout.build_stop_reason(step_info)
                    should_stop = True
            elif message_type == "done":
                done_step_idx = int(message["step_idx"])
                step_count = max(step_count, done_step_idx)
                step_info = rollout.build_real_step_info(
                    info=message.get("info", {}),
                    done=True,
                    vise_pose_w=rollout.ENV_CONFIG["vise_pose_w"],
                    action_info=message.get("action_info"),
                    obs=message.get("obs"),
                )
                success = bool(step_info.get("vise_eef_world_pos_stop", False))
                stop_reason = rollout.build_stop_reason(step_info)
                should_stop = True
            elif message_type in {"finished", "stopped"}:
                should_stop = True
            elif message_type == "error":
                worker_error = message["error"]
                should_stop = True

            if should_stop:
                stop_event.set()

        worker.join(timeout=2.0)
        if worker_error is not None:
            raise RuntimeError(f"异步 RL 线程执行失败: {worker_error}") from worker_error
        return {
            "returncode": 0,
            "run_id": run_id,
            "csv_path": str(rbf_csv_path),
            "success": bool(success),
            "stop_reason": stop_reason,
            "step_count": int(step_count),
            "duration_sec": float(time.time() - start_time),
        }
    except Exception as exc:  # noqa: BLE001 - objective can still be computed from CSV.
        return {
            "returncode": 1,
            "run_id": run_id,
            "csv_path": str(rbf_csv_path),
            "success": bool(success),
            "stop_reason": stop_reason,
            "step_count": int(step_count),
            "duration_sec": float(time.time() - start_time),
            "error": repr(exc),
        }
    finally:
        stop_event.set()
        csv_logger.close()
        env.stop_servo(timeout_sec=2.0)


def evaluate_candidate_in_process(
    *,
    args,
    env,
    policy,
    candidate_dir: Path,
    label: str,
    eval_idx: int,
    reset_pose: dict | None,
    weights: np.ndarray,
) -> dict:
    candidate_dir = Path(candidate_dir)
    eval_dir = candidate_dir / f"eval_{eval_idx:02d}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = candidate_csv_paths(candidate_dir)
    rows_before = read_rows_by_run(csv_paths)
    run_ids_before = set(rows_before)

    if args.dry_run:
        result = {
            "label": label,
            "eval_idx": int(eval_idx),
            "success": False,
            "objective_score": float(args.failure_objective),
            "objective_source": "dry_run",
            "new_run_ids": [],
            "reset_returncode": 0,
            "reset_attempts": [],
            "reset_pose": reset_pose,
            "sample_returncode": 0,
            "sample_result": {"stop_reason": "dry_run"},
        }
        if bool(args.enable_rbf_correction):
            print(
                f"[sample {label} eval{eval_idx:02d}] "
                f"success={int(bool(result['success']))} | "
                f"reason={describe_sample_stop_reason(result)} | "
                f"J={format_objective(result['objective_score'])} | "
                f"source={result['objective_source']}"
            )
        return result

    set_env_rbf_weights(
        env,
        weights,
        apply_to_control=args.enable_rbf_correction,
    )
    reset_result, reset_results = run_pre_rl_reset_with_retry(
        args=args,
        env=env,
        label=label,
        eval_idx=eval_idx,
        reset_pose=reset_pose,
    )
    if int(reset_result["returncode"]) != 0:
        reason = format_reset_failure(reset_result, reset_results)
        raise RuntimeError(
            "Reset failed after all retry attempts; aborting auto-run to avoid "
            f"polluting paper objective. label={label}, eval_idx={eval_idx}, "
            f"reason={reason}"
        )

    time.sleep(max(float(args.sleep_between_steps_sec), 0.0))
    sample_result = run_policy_rollout_in_process(
        args=args,
        env=env,
        policy=policy,
        candidate_dir=candidate_dir,
        label=label,
        eval_idx=eval_idx,
    )

    rows_after = read_rows_by_run(csv_paths)
    new_run_ids = sorted(set(rows_after) - run_ids_before)
    objective_score = compute_objective_for_runs(rows_after, new_run_ids)
    objective_source = "rollout_csv"
    if objective_score is None:
        objective_score = float(args.failure_objective)
        objective_source = "failure_objective_no_valid_rollout"
    elif sample_hit_wrench_limit(sample_result):
        objective_score = float(objective_score) + float(
            args.wrench_limit_objective_penalty
        )
        objective_source = (
            f"rollout_csv+wrench_limit_penalty"
            f"({float(args.wrench_limit_objective_penalty):.3f})"
        )

    result = {
        "label": label,
        "eval_idx": int(eval_idx),
        "success": bool(sample_result and sample_result.get("success", False)),
        "objective_score": float(objective_score),
        "objective_source": objective_source,
        "new_run_ids": new_run_ids,
        "reset_returncode": int(reset_result["returncode"]),
        "reset_attempts": reset_results,
        "reset_pose": reset_pose,
        "sample_returncode": None if sample_result is None else int(sample_result["returncode"]),
        "sample_result": sample_result,
    }
    if bool(args.enable_rbf_correction):
        print(
            f"[sample {label} eval{eval_idx:02d}] "
            f"success={int(bool(result['success']))} | "
            f"reason={describe_sample_stop_reason(result)} | "
            f"J={format_objective(result['objective_score'])} | "
            f"source={result['objective_source']}"
        )
    return result


def describe_sample_stop_reason(result: dict) -> str:
    sample_result = result.get("sample_result") or {}
    if sample_result.get("stop_reason"):
        return str(sample_result["stop_reason"])
    if sample_result.get("error"):
        return f"sample_error: {sample_result['error']}"
    if bool(result.get("success", False)):
        return "success"
    failure_reason = describe_failure_reason(result)
    return failure_reason if failure_reason else "unknown"


def describe_failure_reason(result: dict) -> str:
    if bool(result.get("success", False)):
        return ""

    if result.get("objective_source") == "dry_run":
        return "dry_run"

    reset_returncode = result.get("reset_returncode")
    if reset_returncode is not None and int(reset_returncode) != 0:
        attempts = result.get("reset_attempts") or []
        last_attempt = attempts[-1] if attempts else {}
        error = last_attempt.get("error")
        if error:
            return f"reset_failed: {error}"
        return f"reset_failed: returncode={reset_returncode}"

    sample_result = result.get("sample_result") or {}
    if sample_result.get("error"):
        return f"sample_error: {sample_result['error']}"
    if sample_result.get("stop_reason"):
        return str(sample_result["stop_reason"])

    sample_returncode = result.get("sample_returncode")
    if sample_returncode is not None and int(sample_returncode) != 0:
        return f"sample_failed: returncode={sample_returncode}"

    objective_source = result.get("objective_source")
    if objective_source and objective_source != "rollout_csv":
        return str(objective_source)

    return "not_reached"


def read_current_weights(config_path: Path) -> np.ndarray:
    _, rbf_payload = load_rbf_config(config_path)
    rbf_payload = ensure_rbf_arrays(rbf_payload)
    return np.asarray(rbf_payload["weights"], dtype=np.float64)


def load_start_config(args):
    start_config_path = args.base_config_path
    if args.latest_config_path.exists() and not args.fresh:
        start_config_path = args.latest_config_path
    source_payload, rbf_payload = load_start_rbf_config(args, start_config_path)
    rbf_payload = apply_rbf_json_defaults(
        rbf_payload,
        use_feature_normalization=args.rbf_use_feature_normalization,
    )
    return start_config_path, source_payload, rbf_payload


def make_finetune_argv(args) -> list[str]:
    argv = [
        "finetune_rbf_weights_onpolicy_paper.py",
        "--csv-path",
        str(args.csv_path),
        "--output-path",
        str(args.finetune_output_path),
        "--rbf-config-path",
        str(args.current_config_path),
        "--state-path",
        str(args.finetune_state_path),
        "--state-output-path",
        str(args.finetune_state_path),
        "--log-path",
        str(args.finetune_log_path),
        "--min-new-rows-to-update",
        str(args.min_new_rows_to_update),
        "--min-new-contact-rows-to-update",
        str(args.min_new_contact_rows_to_update),
        "--min-new-runs-to-update",
        str(args.min_new_runs_to_update),
        "--ridge-alpha",
        str(args.ridge_alpha),
        "--prior-alpha",
        str(args.prior_alpha),
        "--max-stiffness-weight-step",
        str(args.max_stiffness_weight_step),
        "--max-damping-weight-step",
        str(args.max_damping_weight_step),
        "--expected-parameter-interface",
        "full_12d",
    ]
    if args.max_weight_step is not None:
        argv.extend(["--max-weight-step", str(args.max_weight_step)])
    if args.require_apply_to_control:
        argv.append("--require-apply-to-control")
    for option_name, value in [
        ("--k-kf", args.k_kf),
        ("--k-kv", args.k_kv),
        ("--k-df", args.k_df),
        ("--k-dv", args.k_dv),
        ("--k-rho-f", args.k_rho_f),
        ("--k-rho-v", args.k_rho_v),
        ("--delta-K-max", args.delta_K_max),
        ("--delta-D-max", args.delta_D_max),
        ("--rho-max", args.rho_max),
    ]:
        argv.append(option_name)
        argv.extend(str(item) for item in np.asarray(value, dtype=np.float64).reshape(-1))
    return argv


def run_paper_finetune_in_process(args) -> dict:
    original_argv = list(sys.argv)
    sys.argv = make_finetune_argv(args)
    started_at = now_string()
    start_time = time.time()
    result = {
        "started_at": started_at,
        "finished_at": None,
        "duration_sec": None,
        "returncode": 0,
        "error": None,
        "argv": list(sys.argv),
    }
    try:
        finetune_paper.main()
    except Exception as exc:  # noqa: BLE001 - keep state/logging coherent.
        result["returncode"] = 1
        result["error"] = repr(exc)
    finally:
        sys.argv = original_argv
    result["finished_at"] = now_string()
    result["duration_sec"] = float(time.time() - start_time)
    return result


def extract_latest_update_metrics(output_path: Path, state_path: Path) -> tuple[dict, float | None]:
    payload = load_json_or_default(output_path, {})
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    update_metrics = metadata.get("update_metrics", {})
    run_summary = metadata.get("run_summary")
    if not isinstance(run_summary, dict):
        finetune_state = load_json_or_default(state_path, {})
        run_summary = finetune_state.get("last_run_summary", {})
    objective_scores = [
        float(item["objective_score"])
        for item in run_summary.values()
        if isinstance(item, dict) and "objective_score" in item
    ]
    objective_mean = None if not objective_scores else float(np.mean(objective_scores))
    return update_metrics if isinstance(update_metrics, dict) else {}, objective_mean


def summarize_failure_reasons(rollout_results: list[dict]) -> str:
    reasons = [
        describe_failure_reason(item)
        for item in rollout_results
        if not bool(item.get("success", False))
    ]
    reasons = [reason for reason in reasons if reason]
    if not reasons:
        return ""
    counts = {}
    for reason in reasons:
        counts[reason] = counts.get(reason, 0) + 1
    return "; ".join(
        f"{reason} x{count}" if count > 1 else reason
        for reason, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    )


def main():
    args = parse_args()
    resolve_paths(args)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    args.auto_dir.mkdir(parents=True, exist_ok=True)
    args.latest_dir.mkdir(parents=True, exist_ok=True)

    if args.fresh:
        for stale_path in [args.state_path, args.finetune_state_path]:
            if stale_path.exists():
                stale_path.unlink()

    start_config_path, source_payload, rbf_payload = load_start_config(args)
    current_weights = np.asarray(rbf_payload["weights"], dtype=np.float64)
    if start_config_path is None:
        args.current_config_path = args.latest_config_path
        write_rbf_config(
            path=args.current_config_path,
            source_payload=source_payload,
            rbf_payload=rbf_payload,
            weights=current_weights,
            metadata_updates={
                "generated_by": "demo/demo_auto_run_rbf_onpolicy_paper.py",
                "generated_at": now_string(),
                "source": "builtin_default_rbf_config",
            },
        )
    else:
        args.current_config_path = Path(start_config_path)

    state = load_json_or_default(args.state_path, {}) if not args.fresh else {}
    start_update = int(state.get("update", 0)) + 1 if state else 1

    print("paper auto-run mode: one process, one RLEnv_Rbf_Comp2 residual instance")
    print(f"base_config={format_config_source(start_config_path)}")
    print(f"result_dir={args.result_dir}")
    print(f"auto_dir={args.auto_dir}")
    print(f"csv_path={args.csv_path}")
    print(f"finetune_script={Path(finetune_paper.__file__).resolve()}")
    print(f"enable_rbf_correction={args.enable_rbf_correction}")
    print(f"rbf_use_feature_normalization={args.rbf_use_feature_normalization}")
    print(f"rollouts_per_update={args.rollouts_per_update}")

    env = None
    policy = None
    if not args.dry_run:
        rollout = load_rollout_demo()
        env_config, loaded_rbf_config_path = build_runtime_env_config(
            args,
            args.current_config_path,
        )
        env = rollout.RLEnv_Rbf_Comp(rollout.get_data_path, config=env_config)
        policy = rollout.build_policy_from_env(env, rollout.ACTOR_PATH)
        print(f"runtime_rbf_config={loaded_rbf_config_path}")
        print(f"actor_path={rollout.ACTOR_PATH}")

    latest_objective_mean = state.get("last_objective_mean")
    try:
        for update_idx in range(start_update, int(args.max_updates) + 1):
            update_dir = args.auto_dir / f"update_{update_idx:04d}"
            update_dir.mkdir(parents=True, exist_ok=True)
            rollout_results = []
            rng = np.random.default_rng(int(args.random_seed) + int(update_idx) * 1009)

            print(
                f"\n[update {update_idx}/{args.max_updates}] collect "
                f"{args.rollouts_per_update} rollouts with current W"
            )
            for rollout_idx in range(1, int(args.rollouts_per_update) + 1):
                reset_pose = sample_pre_rl_random_pose(rng)
                try:
                    result = evaluate_candidate_in_process(
                        args=args,
                        env=env,
                        policy=policy,
                        candidate_dir=args.result_dir,
                        label=f"paper_update{update_idx:04d}",
                        eval_idx=rollout_idx,
                        reset_pose=reset_pose,
                        weights=current_weights,
                    )
                except Exception as exc:  # noqa: BLE001
                    if not args.keep_going_on_rollout_failure:
                        raise
                    result = {
                        "label": f"paper_update{update_idx:04d}",
                        "eval_idx": int(rollout_idx),
                        "success": False,
                        "objective_score": float(args.failure_objective),
                        "objective_source": "rollout_exception",
                        "new_run_ids": [],
                        "error": repr(exc),
                    }
                    print(f"[rollout {rollout_idx}] failed: {result['error']}")
                rollout_results.append(result)

            new_run_ids = sorted(
                {
                    run_id
                    for result in rollout_results
                    for run_id in result.get("new_run_ids", [])
                }
            )
            objective_scores = [
                float(item["objective_score"])
                for item in rollout_results
                if np.isfinite(float(item.get("objective_score", np.nan)))
            ]
            objective_mean_before = (
                None if not objective_scores else float(np.mean(objective_scores))
            )
            failure_reasons = summarize_failure_reasons(rollout_results)
            atomic_write_json(
                update_dir / "rollout_results.json",
                {
                    "update": int(update_idx),
                    "new_run_ids": new_run_ids,
                    "objective_mean_before_update": objective_mean_before,
                    "failure_reasons": failure_reasons,
                    "rollouts": rollout_results,
                },
            )

            print(
                f"[update {update_idx}] collected runs={len(new_run_ids)} | "
                f"J_mean={format_objective(objective_mean_before)} | "
                f"failures={failure_reasons or 'none'}"
            )

            if args.dry_run:
                finetune_result = {"returncode": 0, "error": None, "dry_run": True}
                update_metrics = {}
                objective_mean_after = objective_mean_before
            else:
                finetune_result = run_paper_finetune_in_process(args)
                atomic_write_json(update_dir / "finetune_result.json", finetune_result)
                if int(finetune_result["returncode"]) != 0:
                    print(
                        f"[update {update_idx}] paper finetune failed: "
                        f"{finetune_result['error']}"
                    )
                    state_payload = {
                        "updated_at": now_string(),
                        "status": "failed",
                        "stop_reason": "paper finetune failed",
                        "update": int(update_idx),
                        "finetune_result": finetune_result,
                        "last_new_run_ids": new_run_ids,
                    }
                    atomic_write_json(args.state_path, state_payload)
                    break

                update_metrics, objective_mean_after = extract_latest_update_metrics(
                    args.finetune_output_path,
                    args.finetune_state_path,
                )
                current_weights = read_current_weights(args.finetune_output_path)
                if env is not None:
                    set_env_rbf_weights(
                        env,
                        current_weights,
                        apply_to_control=args.enable_rbf_correction,
                    )
                copy_if_exists(args.finetune_output_path, args.latest_config_path)
                copy_if_exists(args.finetune_state_path, update_dir / args.finetune_state_path.name)
                copy_if_exists(args.finetune_log_path, update_dir / args.finetune_log_path.name)
                copy_if_exists(args.csv_path, update_dir / args.csv_path.name)
                args.current_config_path = args.finetune_output_path

            latest_objective_mean = objective_mean_after
            state_payload = {
                "updated_at": now_string(),
                "status": "running",
                "update": int(update_idx),
                "latest_config_path": str(args.latest_config_path),
                "finetune_output_path": str(args.finetune_output_path),
                "finetune_state_path": str(args.finetune_state_path),
                "last_new_run_ids": new_run_ids,
                "last_objective_mean": latest_objective_mean,
                "last_update_metrics": update_metrics,
                "enable_rbf_correction": bool(args.enable_rbf_correction),
                "rollouts_per_update": int(args.rollouts_per_update),
                "base_config_path": format_config_source(args.base_config_path),
                "start_config_path": format_config_source(start_config_path),
                "runner": "in_process_paper_auto_run",
            }
            atomic_write_json(args.state_path, state_payload)
            write_summary_row(
                args.summary_log_path,
                {
                    "update": int(update_idx),
                    "rollouts": int(args.rollouts_per_update),
                    "new_run_ids": " ".join(new_run_ids),
                    "objective_mean_before_update": format_objective(objective_mean_before),
                    "objective_mean_after_update": format_objective(objective_mean_after),
                    "finetune_status": "ok" if int(finetune_result["returncode"]) == 0 else "failed",
                    "delta_weight_l2_norm": update_metrics.get("delta_weight_l2_norm", ""),
                    "max_abs_weight_step": update_metrics.get("max_abs_weight_step", ""),
                    "failure_reasons": failure_reasons,
                    "latest_config_path": str(args.latest_config_path),
                },
            )
            print(
                f"[update {update_idx}] finetune ok | "
                f"J_after={format_objective(objective_mean_after)} | "
                f"delta_w={update_metrics.get('delta_weight_l2_norm', 'n/a')} | "
                f"max_step={update_metrics.get('max_abs_weight_step', 'n/a')}"
            )

            if (
                latest_objective_mean is not None
                and float(latest_objective_mean) <= float(args.target_objective_mean)
            ):
                state_payload["status"] = "stopped"
                state_payload["stop_reason"] = (
                    "target_objective_mean reached: "
                    f"{float(latest_objective_mean):.6f} <= "
                    f"{float(args.target_objective_mean):.6f}"
                )
                atomic_write_json(args.state_path, state_payload)
                print(f"停止：{state_payload['stop_reason']}")
                break
        else:
            state_payload = load_json_or_default(args.state_path, {})
            state_payload["status"] = "stopped"
            state_payload["stop_reason"] = f"max_updates reached: {args.max_updates}"
            state_payload["updated_at"] = now_string()
            atomic_write_json(args.state_path, state_payload)
            print(f"停止：{state_payload['stop_reason']}")
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
