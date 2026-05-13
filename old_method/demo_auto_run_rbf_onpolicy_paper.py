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
DEFAULT_ROLLOUTS_PER_UPDATE = 4  # 每次更新前采集多少个 reset+rollout 回合。
DEFAULT_CONVERGENCE_PATIENCE = 3  # 连续多少次真实 rollout objective 无明显改善后，才允许收敛停止。
DEFAULT_OBJECTIVE_MIN_ABS_IMPROVEMENT = 0.05  # 小于该绝对下降量视为 J_mean 无明显改善。
DEFAULT_OBJECTIVE_MIN_REL_IMPROVEMENT = 0.03  # 小于该相对下降比例视为 J_mean 无明显改善。
DEFAULT_TEACHER_MEAN_IMPROVEMENT_THRESHOLD = 1.0e-5  # teacher 回放优化平均收益小于该值时视为方向变弱。
DEFAULT_TEACHER_MAX_DELTA_K_THRESHOLD = 1.0  # teacher 目标中最大 |delta K| 小于该值时视为 K 方向很小。
DEFAULT_TEACHER_MAX_DELTA_D_THRESHOLD = 3.0  # teacher 目标中最大 |delta D| 小于该值时视为 D 方向很小。
DEFAULT_TEACHER_FIT_WEIGHTED_RMSE_THRESHOLD = 2.0  # RBF 拟合 teacher 的平均 weighted RMSE 小于该值时视为拟合充分。
DEFAULT_ENABLE_UPDATE_ACCEPTANCE = True  # 新 W 先作为 candidate，真实 rollout 明显变差时回滚。
DEFAULT_ACCEPTANCE_MAX_ABS_REGRESSION = 0.15  # candidate J_mean 比 accepted baseline 允许的最大绝对退化。
DEFAULT_ACCEPTANCE_MAX_REL_REGRESSION = 0.10  # candidate J_mean 比 accepted baseline 允许的最大相对退化。
DEFAULT_EVAL_ONLY = True  # 为 True 时只评估固定 RBF 权重，不执行 on-policy 更新。
DEFAULT_EVAL_ROLLOUTS = 20  # eval-only 模式默认评估多少个 rollout。
DEFAULT_EVAL_CONFIG = "accepted"  # eval-only 默认评估最近被接受的 RBF 配置。
DEFAULT_ENABLE_RBF_CORRECTION = True  # 采样时是否真的将 RBF 补偿应用到导纳参数。
DEFAULT_ENABLE_POLICY_UPDATE = DEFAULT_ENABLE_RBF_CORRECTION  # 是否在采样后执行 on-policy RBF 权重更新。
DEFAULT_CLUSTER_ROLLOUTS = 50  # 仅 cluster 采样模式下采集多少个 rollout。
DEFAULT_RBF_USE_FEATURE_NORMALIZATION = True  # 是否使用 feature_scales 对 RBF 输入特征归一化。
DEFAULT_PARAMETER_SCOPE = "full_12d"  # 可改为 "full_18d" 以同时更新 K/D/dxd；默认保持 12D 不变。
DEFAULT_RBF_FEATURE_MODE = "windowed_wrench_velocity_error_5x12d"
DEFAULT_RBF_FEATURE_WINDOW_SIZE = 5
DEFAULT_RBF_FEATURE_SAMPLE_PERIOD_SEC = 0.005
DEFAULT_RBF_RESIDUAL_UPDATE_PERIOD_SEC = 0.025
DEFAULT_RBF_MIN_CONTACT_AGE_SEC = 0.025
DEFAULT_FAILURE_OBJECTIVE = 1.0e2  # rollout 没有有效 objective 时使用的惩罚分数。
DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY = 80.0  # 因力/力矩过大停止时额外加入 objective 的惩罚。
DEFAULT_RANDOM_SEED = 7  # 随机 reset pose 使用的基础随机种子。
DEFAULT_VISE_POSE_XY_RANDOM_RADIUS = 0.0  # 每回合在标称 vise_pose_w 前两维周围圆盘内随机化的半径，单位 m；0 表示关闭。

DEFAULT_MIN_NEW_ROWS_TO_UPDATE = 4  # 允许 finetune 的最少新增 CSV 行数。
DEFAULT_MIN_NEW_CONTACT_ROWS_TO_UPDATE = 400  # 允许 finetune 的最少新增接触样本行数。
DEFAULT_MIN_NEW_RUNS_TO_UPDATE = 4  # 允许 finetune 的最少新增 run_id 数量。
DEFAULT_PRE_RESET_SLEEP_SEC = 2.0  # 每次 reset 前等待的秒数。
DEFAULT_SLEEP_BETWEEN_STEPS_SEC = 1.0  # reset 完成到 rollout 开始之间等待的秒数。
DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS = 2  # reset 失败时最多重试次数。
DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC = 5.0  # reset 重试之间等待的秒数。
CSV_FILENAMES = ("rbf_input_samples.csv", "rbf_input_samples_shadow.csv")
DEFAULT_RBF_FEATURE_DIM = 12 * DEFAULT_RBF_FEATURE_WINDOW_SIZE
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
DEFAULT_RBF_DXD_PARAMETER_NAMES = [
    "dxd_x",
    "dxd_y",
    "dxd_z",
    "dxd_rx",
    "dxd_ry",
    "dxd_rz",
]
DEFAULT_RBF_ALL_WITH_DXD_PARAMETER_NAMES = (
    DEFAULT_RBF_ALL_PARAMETER_NAMES + DEFAULT_RBF_DXD_PARAMETER_NAMES
)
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
        [3.0 / 180.0 * np.pi, 3.0 / 180.0 * np.pi],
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
        "--enable-policy-update",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_POLICY_UPDATE,
        help=(
            "Run paper on-policy finetune after each rollout batch. "
            "Use --no-enable-policy-update to collect cluster data only."
        ),
    )
    parser.add_argument(
        "--cluster-rollouts",
        type=int,
        default=DEFAULT_CLUSTER_ROLLOUTS,
        help=(
            "How many rollouts to collect when --no-enable-policy-update is used. "
            "This value is ignored during normal on-policy updates."
        ),
    )
    parser.add_argument(
        "--convergence-patience",
        type=int,
        default=DEFAULT_CONVERGENCE_PATIENCE,
        help=(
            "Stop only after this many consecutive updates satisfy the rollout "
            "plateau condition and the optimizer-teacher convergence checks."
        ),
    )
    parser.add_argument(
        "--objective-min-abs-improvement",
        type=float,
        default=DEFAULT_OBJECTIVE_MIN_ABS_IMPROVEMENT,
        help="Minimum absolute J_mean decrease required to reset the plateau counter.",
    )
    parser.add_argument(
        "--objective-min-rel-improvement",
        type=float,
        default=DEFAULT_OBJECTIVE_MIN_REL_IMPROVEMENT,
        help="Minimum relative J_mean decrease required to reset the plateau counter.",
    )
    parser.add_argument(
        "--teacher-mean-improvement-threshold",
        type=float,
        default=DEFAULT_TEACHER_MEAN_IMPROVEMENT_THRESHOLD,
        help="Convergence check threshold for label_debug.mean_objective_improvement.",
    )
    parser.add_argument(
        "--teacher-max-delta-K-threshold",
        type=float,
        default=DEFAULT_TEACHER_MAX_DELTA_K_THRESHOLD,
        help="Convergence check threshold for label_debug.max_abs_delta_K_target.",
    )
    parser.add_argument(
        "--teacher-max-delta-D-threshold",
        type=float,
        default=DEFAULT_TEACHER_MAX_DELTA_D_THRESHOLD,
        help="Convergence check threshold for label_debug.max_abs_delta_D_target.",
    )
    parser.add_argument(
        "--teacher-fit-weighted-rmse-threshold",
        type=float,
        default=DEFAULT_TEACHER_FIT_WEIGHTED_RMSE_THRESHOLD,
        help="Convergence check threshold for fit_metrics.weighted_rmse_mean.",
    )
    parser.add_argument(
        "--enable-update-acceptance",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_UPDATE_ACCEPTANCE,
        help=(
            "Treat each freshly fitted W as a candidate. The next rollout batch "
            "accepts it only if J_mean does not regress beyond the configured tolerance."
        ),
    )
    parser.add_argument(
        "--acceptance-max-abs-regression",
        type=float,
        default=DEFAULT_ACCEPTANCE_MAX_ABS_REGRESSION,
        help="Maximum absolute J_mean regression allowed before rolling back a candidate W.",
    )
    parser.add_argument(
        "--acceptance-max-rel-regression",
        type=float,
        default=DEFAULT_ACCEPTANCE_MAX_REL_REGRESSION,
        help="Maximum relative J_mean regression allowed before rolling back a candidate W.",
    )
    parser.add_argument(
        "--eval-only",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_EVAL_ONLY,
        help="Run fixed-weight rollout evaluation only; do not finetune or update state.",
    )
    parser.add_argument(
        "--eval-rollouts",
        type=int,
        default=DEFAULT_EVAL_ROLLOUTS,
        help="Number of rollout episodes to collect in --eval-only mode.",
    )
    parser.add_argument(
        "--eval-config",
        type=str,
        default=DEFAULT_EVAL_CONFIG,
        choices=["accepted", "latest", "base"],
        help=(
            "Which RBF config to evaluate in --eval-only mode. `accepted` uses "
            "auto_run_paper/latest/rbf_weight_accepted.json when available; "
            "`latest` uses the latest candidate; `base` uses the normal base search."
        ),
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
        "--parameter-scope",
        type=str,
        default=DEFAULT_PARAMETER_SCOPE,
        choices=["core_6d", "full_12d", "full_18d"],
        help="RBF output interface. Default full_12d keeps the current K/D-only behavior.",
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
    parser.add_argument(
        "--max-dxd-weight-step",
        type=float,
        default=finetune_paper.config["max_dxd_weight_step"],
    )
    parser.add_argument(
        "--label-source",
        type=str,
        default=finetune_paper.config["label_source"],
        choices=["optimizer_teacher", "heuristic"],
        help=(
            "Finetune target generator. optimizer_teacher replays saved trajectory "
            "rows offline and solves the admittance optimizer for delta K/D labels."
        ),
    )
    for option_name, config_key, help_text in [
        ("--teacher-horizon-sec", "teacher_horizon_sec", "Offline optimizer replay horizon in seconds."),
        ("--teacher-dt", "teacher_dt", "Offline optimizer integration dt; match saved CSV row period."),
        ("--teacher-objective-w", "teacher_objective_w", "Offline optimizer objective blend weight."),
        ("--teacher-damping-scale", "teacher_damping_scale", "Fallback D = scale * sqrt(M * K) factor."),
        ("--teacher-delta-regularization", "teacher_delta_regularization", "L2 regularization on delta K/D labels."),
        ("--teacher-delta-rate-regularization", "teacher_delta_rate_regularization", "Rate regularization for offline teacher labels."),
        ("--teacher-target-scale", "teacher_target_scale", "Scale applied to optimizer-teacher delta K/D/dxd labels before fitting."),
        ("--teacher-ftol", "teacher_ftol", "Minimum objective/step tolerance for offline teacher solves."),
        ("--teacher-finite-diff-eps", "teacher_finite_diff_eps", "Minimum initial coordinate-search step for teacher solves."),
    ]:
        parser.add_argument(
            option_name,
            type=float,
            default=finetune_paper.config[config_key],
            help=help_text,
        )
    parser.add_argument(
        "--teacher-maxiter",
        type=int,
        default=finetune_paper.config["teacher_maxiter"],
        help="Maximum coordinate-search sweeps for each offline teacher solve.",
    )
    parser.add_argument(
        "--teacher-accept-failed-improvement",
        action=argparse.BooleanOptionalAction,
        default=finetune_paper.config["teacher_accept_failed_improvement"],
    )
    for option_name, config_key, help_text in [
        ("--teacher-force-clip", "teacher_force_clip", "Per-axis wrench clip for offline optimizer replay."),
        ("--teacher-k-min", "teacher_k_min", "Per-axis minimum applied K in offline optimizer."),
        ("--teacher-k-max", "teacher_k_max", "Per-axis maximum applied K in offline optimizer."),
        ("--teacher-d-min", "teacher_d_min", "Per-axis minimum applied D in offline optimizer."),
        ("--teacher-d-max", "teacher_d_max", "Per-axis maximum applied D in offline optimizer."),
        ("--teacher-md", "teacher_md", "Per-axis admittance mass used by offline optimizer."),
        ("--teacher-error-weights", "teacher_error_weights", "Per-axis error weights for offline optimizer."),
        ("--teacher-velocity-error-weights", "teacher_velocity_error_weights", "Per-axis velocity-error weights for offline optimizer."),
    ]:
        parser.add_argument(
            option_name,
            nargs="+",
            type=float,
            default=finetune_paper.config[config_key],
            help=help_text,
        )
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
    parser.add_argument(
        "--vise-pose-xy-random-radius",
        type=float,
        default=DEFAULT_VISE_POSE_XY_RANDOM_RADIUS,
        help=(
            "Randomize vise_pose_w x/y every rollout by sampling uniformly inside "
            "a disk with this radius around the nominal x/y position, in meters. "
            "Use 0 to disable."
        ),
    )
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
    args.accepted_config_path = args.latest_dir / "rbf_weight_accepted.json"
    args.state_path = args.auto_dir / "paper_auto_state.json"
    args.summary_log_path = args.auto_dir / "paper_auto_summary.csv"
    args.finetune_state_path = args.result_dir / "rbf_weight_onpolicy_state.json"
    args.finetune_output_path = args.result_dir / CONFIG_FILENAME
    args.finetune_log_path = args.result_dir / "finetune_rbf_weights_onpolicy_paper.log"
    args.csv_path = args.result_dir / "rbf_input_samples.csv"
    args.base_config_path = resolve_base_config_path(args)
    args.parameter_scope = str(args.parameter_scope)


def resolve_base_config_path(args) -> Path | None:
    if args.base_config_path is not None:
        explicit_path = Path(args.base_config_path)
        if explicit_path.exists():
            return explicit_path
        print(
            f"[warn] base config not found: {explicit_path}; "
            "falling back to default search chain."
        )

    if bool(getattr(args, "eval_only", False)):
        eval_config = str(getattr(args, "eval_config", DEFAULT_EVAL_CONFIG))
        if eval_config == "accepted" and args.accepted_config_path.exists():
            return args.accepted_config_path
        if eval_config == "latest" and args.latest_config_path.exists():
            return args.latest_config_path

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
        "acceptance_status",
        "acceptance_reference_objective",
        "acceptance_regression",
        "acceptance_threshold",
        "delta_weight_l2_norm",
        "max_abs_weight_step",
        "teacher_mean_improvement",
        "teacher_max_delta_K",
        "teacher_max_delta_D",
        "teacher_fit_rmse",
        "objective_plateau_streak",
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


def sample_vise_pose_w_for_eval(
    *,
    nominal_vise_pose_w,
    xy_radius: float,
    rng,
) -> tuple[np.ndarray, list[float]]:
    vise_pose_w = np.asarray(nominal_vise_pose_w, dtype=np.float64).reshape(7).copy()
    xy_offset = np.zeros(2, dtype=np.float64)
    radius = max(float(xy_radius), 0.0)
    if radius > 0.0:
        rho = radius * np.sqrt(float(rng.uniform(0.0, 1.0)))
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        xy_offset[0] = rho * np.cos(theta)
        xy_offset[1] = rho * np.sin(theta)
        vise_pose_w[0:2] += xy_offset
    return vise_pose_w, [float(xy_offset[0]), float(xy_offset[1])]


def apply_vise_pose_w_for_eval(*, env, rollout, vise_pose_w) -> list[float]:
    vise_pose_array = np.asarray(vise_pose_w, dtype=np.float64).reshape(7).copy()
    vise_pose_list = [float(value) for value in vise_pose_array]
    if env is not None:
        env.vise_pose_w = vise_pose_array.copy()
        env.config["vise_pose_w"] = list(vise_pose_list)
    if rollout is not None and hasattr(rollout, "ENV_CONFIG"):
        rollout.ENV_CONFIG["vise_pose_w"] = list(vise_pose_list)
    return vise_pose_list


def prepare_vise_pose_for_rollout(*, args, env, rng, reset_pose: dict) -> tuple[list[float], list[float]]:
    rollout = load_rollout_demo()
    nominal_vise_pose_w = np.asarray(
        getattr(args, "nominal_vise_pose_w", rollout.ENV_CONFIG["vise_pose_w"]),
        dtype=np.float64,
    ).reshape(7)
    vise_pose_w, vise_xy_offset = sample_vise_pose_w_for_eval(
        nominal_vise_pose_w=nominal_vise_pose_w,
        xy_radius=float(args.vise_pose_xy_random_radius),
        rng=rng,
    )
    vise_pose_list = apply_vise_pose_w_for_eval(
        env=env,
        rollout=rollout,
        vise_pose_w=vise_pose_w,
    )
    reset_pose["vise_pose_w"] = vise_pose_list
    reset_pose["vise_xy_offset"] = vise_xy_offset
    reset_pose["vise_xy_random_radius"] = float(args.vise_pose_xy_random_radius)
    return vise_pose_list, vise_xy_offset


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
        repeat_count = int(np.ceil(feature_dim / max(len(base_scales), 1)))
        base_scales = (base_scales * repeat_count)[:feature_dim]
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
    parameter_scope = str(parameter_scope).strip().lower()
    if parameter_scope == "core_6d":
        return list(DEFAULT_RBF_CORE_PARAMETER_NAMES)
    if parameter_scope == "full_12d":
        return list(DEFAULT_RBF_ALL_PARAMETER_NAMES)
    if parameter_scope == "full_18d":
        return list(DEFAULT_RBF_ALL_WITH_DXD_PARAMETER_NAMES)
    raise ValueError(
        "`parameter_scope` must be one of ['core_6d', 'full_12d', 'full_18d'], "
        f"got {parameter_scope!r}."
    )


def expand_rbf_payload_to_parameter_scope(rbf_payload: dict, parameter_scope: str) -> tuple[dict, bool]:
    target_names = default_rbf_parameter_names(parameter_scope)
    current_names = list(rbf_payload.get("parameter_names", []))
    if current_names == target_names:
        return rbf_payload, False
    extra_current_names = [name for name in current_names if name not in target_names]
    if extra_current_names and not (
        parameter_scope == "full_12d"
        and all(name in DEFAULT_RBF_DXD_PARAMETER_NAMES for name in extra_current_names)
    ):
        raise ValueError(
            "Cannot expand RBF config because it contains parameters outside the "
            f"target scope {parameter_scope!r}: {extra_current_names}."
        )
    weights = np.asarray(rbf_payload.get("weights", []), dtype=np.float64)
    centers = np.asarray(rbf_payload["centers"], dtype=np.float64)
    num_basis = int(centers.reshape(1, -1).shape[0] if centers.ndim == 1 else centers.shape[0])
    weights = weights.reshape(num_basis, len(current_names))
    expanded_weights = np.zeros((num_basis, len(target_names)), dtype=np.float64)
    for old_idx, name in enumerate(current_names):
        if name in target_names:
            expanded_weights[:, target_names.index(name)] = weights[:, old_idx]

    expanded_payload = dict(rbf_payload)
    expanded_payload["parameter_names"] = target_names
    expanded_payload["weights"] = expanded_weights

    def _expand_vector(key: str, default_by_name: dict[str, float] | None = None):
        if key not in expanded_payload and default_by_name is None:
            return
        raw_value = expanded_payload.get(key, None)
        if raw_value is None:
            if default_by_name is None:
                return
            expanded_payload[key] = [
                float(default_by_name[name]) for name in target_names
            ]
            return
        else:
            current_values = np.asarray(raw_value, dtype=np.float64).reshape(-1)
            if current_values.size == 1:
                current_values = np.full(len(current_names), float(current_values[0]), dtype=np.float64)
            if current_values.size != len(current_names):
                return
        next_values = np.zeros(len(target_names), dtype=np.float64)
        for idx, name in enumerate(target_names):
            if name in current_names:
                next_values[idx] = current_values[current_names.index(name)]
            elif default_by_name is not None:
                next_values[idx] = float(default_by_name[name])
        expanded_payload[key] = next_values.tolist()

    dxd_delta_defaults = {
        "dxd_x": 0.010,
        "dxd_y": 0.010,
        "dxd_z": 0.005,
        "dxd_rx": 0.10,
        "dxd_ry": 0.10,
        "dxd_rz": 0.10,
    }
    dxd_theta_min_defaults = {name: -value for name, value in dxd_delta_defaults.items()}
    dxd_theta_max_defaults = dict(dxd_delta_defaults)
    kd_delta_defaults = {name: 30.0 for name in DEFAULT_RBF_ALL_PARAMETER_NAMES[:6]}
    kd_delta_defaults.update({name: 80.0 for name in DEFAULT_RBF_ALL_PARAMETER_NAMES[6:]})
    theta_min_defaults = {name: 40.0 for name in DEFAULT_RBF_ALL_PARAMETER_NAMES[:6]}
    theta_min_defaults.update({name: 120.0 for name in DEFAULT_RBF_ALL_PARAMETER_NAMES[6:]})
    theta_max_defaults = {name: 220.0 for name in DEFAULT_RBF_ALL_PARAMETER_NAMES[:6]}
    theta_max_defaults.update({name: 600.0 for name in DEFAULT_RBF_ALL_PARAMETER_NAMES[6:]})
    _expand_vector("gamma", {name: 1.0 for name in target_names})
    _expand_vector("lambda", {name: 0.1 for name in target_names})
    _expand_vector("inactive_lambda", {name: 0.15 for name in target_names})
    _expand_vector("delta_max", {**kd_delta_defaults, **dxd_delta_defaults})
    _expand_vector("theta_min", {**theta_min_defaults, **dxd_theta_min_defaults})
    _expand_vector("theta_max", {**theta_max_defaults, **dxd_theta_max_defaults})
    return expanded_payload, True


def build_builtin_default_rbf_config(args) -> dict:
    feature_dim = int(DEFAULT_RBF_FEATURE_DIM)
    num_basis = int(DEFAULT_RBF_NUM_BASIS)
    parameter_names = default_rbf_parameter_names(args.parameter_scope)

    centers = np.zeros((num_basis, feature_dim), dtype=np.float64)
    for basis_idx in range(1, num_basis):
        feature_idx = (basis_idx - 1) % feature_dim
        level = 0.5 + 0.25 * ((basis_idx - 1) // feature_dim)
        centers[basis_idx, feature_idx] = level

    base_12d_widths = np.asarray(
        [0.60, 0.60, 0.60, 0.50, 0.50, 0.50, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40],
        dtype=np.float64,
    )
    if feature_dim % 12 == 0:
        base_widths = np.tile(base_12d_widths, int(feature_dim // 12))
    else:
        base_widths = np.full(feature_dim, 2.0, dtype=np.float64)
    widths = np.tile(base_widths.reshape(1, -1), (num_basis, 1))
    weights = np.zeros((num_basis, len(parameter_names)), dtype=np.float64)

    rbf_config = {
        "enabled": True,
        "apply_to_control": bool(args.enable_rbf_correction),
        "feature_mode": DEFAULT_RBF_FEATURE_MODE,
        "feature_window_size": int(DEFAULT_RBF_FEATURE_WINDOW_SIZE),
        "feature_sample_period_sec": float(DEFAULT_RBF_FEATURE_SAMPLE_PERIOD_SEC),
        "residual_update_period_sec": float(DEFAULT_RBF_RESIDUAL_UPDATE_PERIOD_SEC),
        "min_contact_age_for_rbf_sec": float(DEFAULT_RBF_MIN_CONTACT_AGE_SEC),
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

    def obs_for_rollout_diagnostics(obs):
        if obs is None:
            return None
        expected_size = int(
            rollout.ENV_CONFIG["history_len"]
            * (rollout.ENV_CONFIG["kin_obs_dim"] + rollout.ENV_CONFIG["force_obs_dim"])
        )
        obs_array = np.asarray(obs)
        if obs_array.size != expected_size:
            return None
        return obs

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
                    obs=obs_for_rollout_diagnostics(message.get("obs")),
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
                    obs=obs_for_rollout_diagnostics(message.get("obs")),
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
    if (
        args.latest_config_path.exists()
        and not args.fresh
        and not bool(getattr(args, "eval_only", False))
    ):
        start_config_path = args.latest_config_path
    source_payload, rbf_payload = load_start_rbf_config(args, start_config_path)
    rbf_payload = apply_rbf_json_defaults(
        rbf_payload,
        use_feature_normalization=args.rbf_use_feature_normalization,
    )
    rbf_payload, expanded_parameters = expand_rbf_payload_to_parameter_scope(
        rbf_payload,
        args.parameter_scope,
    )
    args.start_config_expanded_parameters = bool(expanded_parameters)
    if expanded_parameters and isinstance(source_payload, dict):
        source_payload = dict(source_payload)
        source_payload["rbf_admittance_compensation"] = rbf_payload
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
        "--max-dxd-weight-step",
        str(args.max_dxd_weight_step),
        "--expected-parameter-interface",
        str(args.parameter_scope),
        "--label-source",
        str(args.label_source),
        "--teacher-horizon-sec",
        str(args.teacher_horizon_sec),
        "--teacher-dt",
        str(args.teacher_dt),
        "--teacher-objective-w",
        str(args.teacher_objective_w),
        "--teacher-damping-scale",
        str(args.teacher_damping_scale),
        "--teacher-delta-regularization",
        str(args.teacher_delta_regularization),
        "--teacher-delta-rate-regularization",
        str(args.teacher_delta_rate_regularization),
        "--teacher-target-scale",
        str(args.teacher_target_scale),
        "--teacher-maxiter",
        str(args.teacher_maxiter),
        "--teacher-ftol",
        str(args.teacher_ftol),
        "--teacher-finite-diff-eps",
        str(args.teacher_finite_diff_eps),
    ]
    argv.append(
        "--teacher-accept-failed-improvement"
        if args.teacher_accept_failed_improvement
        else "--teacher-reject-failed-improvement"
    )
    if args.max_weight_step is not None:
        argv.extend(["--max-weight-step", str(args.max_weight_step)])
    if args.require_apply_to_control:
        argv.append("--require-apply-to-control")
    for option_name, value in [
        ("--teacher-force-clip", args.teacher_force_clip),
        ("--teacher-k-min", args.teacher_k_min),
        ("--teacher-k-max", args.teacher_k_max),
        ("--teacher-d-min", args.teacher_d_min),
        ("--teacher-d-max", args.teacher_d_max),
        ("--teacher-md", args.teacher_md),
        ("--teacher-error-weights", args.teacher_error_weights),
        ("--teacher-velocity-error-weights", args.teacher_velocity_error_weights),
    ]:
        argv.append(option_name)
        argv.extend(str(item) for item in np.asarray(value, dtype=np.float64).reshape(-1))
    for option_name, value in [
        ("--k-kf", args.k_kf),
        ("--k-kv", args.k_kv),
        ("--k-df", args.k_df),
        ("--k-dv", args.k_dv),
        ("--k-dxdf", args.k_dxdf),
        ("--k-dxdv", args.k_dxdv),
        ("--f-safe", args.f_safe),
        ("--e-safe", args.e_safe),
        ("--k-rho-f", args.k_rho_f),
        ("--k-rho-v", args.k_rho_v),
        ("--delta-K-max", args.delta_K_max),
        ("--delta-D-max", args.delta_D_max),
        ("--delta-dxd-max", args.delta_dxd_max),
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
    update_metrics = dict(metadata.get("update_metrics", {}))
    if isinstance(metadata.get("label_debug"), dict):
        update_metrics["label_debug"] = metadata["label_debug"]
    if isinstance(metadata.get("fit_metrics"), dict):
        update_metrics["fit_metrics"] = metadata["fit_metrics"]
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


def compute_rollout_result_summary(rollout_results: list[dict]) -> dict:
    objective_scores = [
        float(item["objective_score"])
        for item in rollout_results
        if np.isfinite(float(item.get("objective_score", np.nan)))
    ]
    if objective_scores:
        objective_array = np.asarray(objective_scores, dtype=np.float64)
        objective_summary = {
            "mean": float(np.mean(objective_array)),
            "median": float(np.median(objective_array)),
            "min": float(np.min(objective_array)),
            "max": float(np.max(objective_array)),
            "std": float(np.std(objective_array)),
            "count": int(objective_array.size),
        }
    else:
        objective_summary = {
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "std": None,
            "count": 0,
        }
    success_count = sum(bool(item.get("success", False)) for item in rollout_results)
    return {
        "objective": objective_summary,
        "success_count": int(success_count),
        "failure_count": int(len(rollout_results) - success_count),
        "failure_reasons": summarize_failure_reasons(rollout_results),
    }


def write_eval_summary_row(path: Path, row: dict) -> None:
    fieldnames = [
        "eval_id",
        "config_path",
        "rollouts",
        "objective_mean",
        "objective_median",
        "objective_min",
        "objective_max",
        "objective_std",
        "success_count",
        "failure_count",
        "failure_reasons",
        "result_dir",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size <= 0
    with path.open("a", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fieldnames})


def run_eval_only_mode(
    *,
    args,
    env,
    policy,
    current_weights: np.ndarray,
    start_config_path: Path | None,
) -> None:
    eval_id = f"eval_{time.strftime('%Y%m%d_%H%M%S')}"
    eval_dir = args.auto_dir / "eval_only" / eval_id
    eval_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.random_seed) + 20_000_003)
    rollout_results = []
    print(
        f"eval-only mode: config={format_config_source(start_config_path)} | "
        f"rollouts={int(args.eval_rollouts)} | result_dir={eval_dir}"
    )
    for eval_idx in range(1, int(args.eval_rollouts) + 1):
        reset_pose = sample_pre_rl_random_pose(rng)
        vise_pose_list, vise_xy_offset = prepare_vise_pose_for_rollout(
            args=args,
            env=env,
            rng=rng,
            reset_pose=reset_pose,
        )
        print(
            f"[eval-only {eval_idx}/{int(args.eval_rollouts)}] "
            f"vise_xy=({vise_pose_list[0]:.6f}, {vise_pose_list[1]:.6f}) | "
            f"offset=({vise_xy_offset[0]:+.6f}, {vise_xy_offset[1]:+.6f})"
        )
        try:
            result = evaluate_candidate_in_process(
                args=args,
                env=env,
                policy=policy,
                candidate_dir=eval_dir,
                label=eval_id,
                eval_idx=eval_idx,
                reset_pose=reset_pose,
                weights=current_weights,
            )
        except Exception as exc:  # noqa: BLE001
            if not args.keep_going_on_rollout_failure:
                raise
            result = {
                "label": eval_id,
                "eval_idx": int(eval_idx),
                "success": False,
                "objective_score": float(args.failure_objective),
                "objective_source": "rollout_exception",
                "new_run_ids": [],
                "error": repr(exc),
            }
            print(f"[eval-only {eval_idx}] failed: {result['error']}")
        rollout_results.append(result)

    summary = compute_rollout_result_summary(rollout_results)
    payload = {
        "eval_id": eval_id,
        "created_at": now_string(),
        "mode": "eval_only",
        "config_path": None if start_config_path is None else str(start_config_path),
        "eval_config": str(args.eval_config),
        "enable_rbf_correction": bool(args.enable_rbf_correction),
        "rbf_use_feature_normalization": bool(args.rbf_use_feature_normalization),
        "random_seed": int(args.random_seed),
        "vise_pose_xy_randomization": {
            "radius": float(args.vise_pose_xy_random_radius),
            "sampling": "uniform_disk",
            "nominal_vise_pose_w": list(
                getattr(args, "nominal_vise_pose_w", [])
            ),
        },
        "summary": summary,
        "rollouts": rollout_results,
    }
    atomic_write_json(eval_dir / "eval_results.json", payload)
    objective = summary["objective"]
    write_eval_summary_row(
        args.auto_dir / "eval_only_summary.csv",
        {
            "eval_id": eval_id,
            "config_path": None if start_config_path is None else str(start_config_path),
            "rollouts": int(args.eval_rollouts),
            "objective_mean": format_objective(objective["mean"]),
            "objective_median": format_objective(objective["median"]),
            "objective_min": format_objective(objective["min"]),
            "objective_max": format_objective(objective["max"]),
            "objective_std": format_objective(objective["std"]),
            "success_count": int(summary["success_count"]),
            "failure_count": int(summary["failure_count"]),
            "failure_reasons": summary["failure_reasons"],
            "result_dir": str(eval_dir),
        },
    )
    print(
        "eval-only done | "
        f"J_mean={format_objective(objective['mean'])} | "
        f"J_median={format_objective(objective['median'])} | "
        f"J_min={format_objective(objective['min'])} | "
        f"J_max={format_objective(objective['max'])} | "
        f"success={int(summary['success_count'])}/{int(args.eval_rollouts)} | "
        f"failures={summary['failure_reasons'] or 'none'}"
    )


def get_rollout_count_for_current_mode(args) -> int:
    if bool(args.enable_policy_update):
        return int(args.rollouts_per_update)
    return int(args.cluster_rollouts)


def parse_csv_bool(value) -> bool:
    normalized = str(value).strip().lower()
    return normalized in {"1", "true", "yes", "y", "on"}


def compute_finetune_data_volume(args) -> dict:
    rows_by_run = read_rows_by_run([args.csv_path])
    finetune_state = load_json_or_default(args.finetune_state_path, {})
    processed_run_ids = set(finetune_state.get("processed_run_ids", []))

    candidate_run_ids = []
    num_new_rows = 0
    num_new_contact_rows = 0
    for run_id, run_rows in rows_by_run.items():
        if run_id in processed_run_ids:
            continue
        if args.require_apply_to_control and not any(
            parse_csv_bool(row.get("rbf_apply_to_control", 0)) for row in run_rows
        ):
            continue
        candidate_run_ids.append(run_id)
        num_new_rows += len(run_rows)
        num_new_contact_rows += sum(
            1
            for row in run_rows
            if parse_csv_bool(row.get("rbf_contact_active", 0))
        )

    candidate_run_ids = sorted(candidate_run_ids)
    return {
        "candidate_run_ids": candidate_run_ids,
        "num_new_runs": int(len(candidate_run_ids)),
        "num_new_rows": int(num_new_rows),
        "num_new_contact_rows": int(num_new_contact_rows),
        "min_new_runs_to_update": int(args.min_new_runs_to_update),
        "min_new_rows_to_update": int(args.min_new_rows_to_update),
        "min_new_contact_rows_to_update": int(args.min_new_contact_rows_to_update),
    }


def describe_finetune_data_volume_short(volume: dict) -> str:
    return (
        f"runs={int(volume.get('num_new_runs', 0))}/"
        f"{int(volume.get('min_new_runs_to_update', 0))}, "
        f"rows={int(volume.get('num_new_rows', 0))}/"
        f"{int(volume.get('min_new_rows_to_update', 0))}, "
        f"contact_rows={int(volume.get('num_new_contact_rows', 0))}/"
        f"{int(volume.get('min_new_contact_rows_to_update', 0))}"
    )


def finetune_data_volume_satisfied(volume: dict) -> tuple[bool, str]:
    reasons = []
    if int(volume.get("num_new_runs", 0)) < int(volume.get("min_new_runs_to_update", 0)):
        reasons.append(
            f"new run_id groups {int(volume.get('num_new_runs', 0))} < "
            f"required {int(volume.get('min_new_runs_to_update', 0))}"
        )
    if int(volume.get("num_new_rows", 0)) < int(volume.get("min_new_rows_to_update", 0)):
        reasons.append(
            f"new rows {int(volume.get('num_new_rows', 0))} < "
            f"required {int(volume.get('min_new_rows_to_update', 0))}"
        )
    if int(volume.get("num_new_contact_rows", 0)) < int(
        volume.get("min_new_contact_rows_to_update", 0)
    ):
        reasons.append(
            f"new contact rows {int(volume.get('num_new_contact_rows', 0))} < "
            f"required {int(volume.get('min_new_contact_rows_to_update', 0))}"
        )
    return not reasons, "; ".join(reasons)


def _finite_or_none(value):
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(parsed):
        return None
    return parsed


def objective_regression_threshold(args, reference_objective: float) -> float:
    return max(
        float(args.acceptance_max_abs_regression),
        float(args.acceptance_max_rel_regression) * max(abs(float(reference_objective)), 1e-12),
    )


def mark_run_ids_as_processed(state_path: Path, run_ids: list[str], *, reason: str) -> None:
    run_ids = sorted({str(run_id) for run_id in run_ids if str(run_id)})
    if not run_ids:
        return
    state = load_json_or_default(state_path, {})
    processed_run_ids = sorted(
        set(str(run_id) for run_id in state.get("processed_run_ids", []))
        | set(run_ids)
    )
    state["processed_run_ids"] = processed_run_ids
    skipped_batches = list(state.get("skipped_run_batches", []))
    skipped_batches.append(
        {
            "updated_at": now_string(),
            "reason": str(reason),
            "run_ids": run_ids,
        }
    )
    state["skipped_run_batches"] = skipped_batches
    atomic_write_json(state_path, state)


def ensure_accepted_config(args, current_config_path: Path) -> Path:
    if not args.accepted_config_path.exists():
        copy_config(current_config_path, args.accepted_config_path)
    return args.accepted_config_path


def evaluate_pending_candidate_acceptance(
    args,
    *,
    pending_candidate: dict | None,
    objective_mean,
    new_run_ids: list[str],
) -> dict:
    if (
        not bool(args.enable_update_acceptance)
        or not isinstance(pending_candidate, dict)
        or not pending_candidate
    ):
        return {"enabled": bool(args.enable_update_acceptance), "status": "not_pending"}

    current_objective = _finite_or_none(objective_mean)
    reference_objective = _finite_or_none(
        pending_candidate.get("reference_objective_mean")
    )
    previous_accepted_path = pending_candidate.get("previous_accepted_config_path")
    if current_objective is None or reference_objective is None:
        return {
            "enabled": True,
            "status": "accepted_no_reference",
            "current_objective_mean": current_objective,
            "reference_objective_mean": reference_objective,
            "new_run_ids": list(new_run_ids),
        }

    threshold = objective_regression_threshold(args, reference_objective)
    regression = float(current_objective - reference_objective)
    accepted = bool(regression <= threshold)
    return {
        "enabled": True,
        "status": "accepted" if accepted else "rejected",
        "current_objective_mean": current_objective,
        "reference_objective_mean": reference_objective,
        "objective_regression": regression,
        "objective_regression_threshold": threshold,
        "candidate_config_path": pending_candidate.get("candidate_config_path"),
        "previous_accepted_config_path": previous_accepted_path,
        "new_run_ids": list(new_run_ids),
    }


def evaluate_optimizer_teacher_convergence_stop(
    args,
    *,
    update_metrics: dict,
    latest_objective_mean,
    previous_best_objective,
    current_plateau_streak: int,
) -> dict:
    patience = int(args.convergence_patience)
    current_objective = _finite_or_none(latest_objective_mean)
    previous_best = _finite_or_none(previous_best_objective)
    min_abs_improvement = float(args.objective_min_abs_improvement)
    min_rel_improvement = float(args.objective_min_rel_improvement)

    if current_objective is None:
        best_objective = previous_best
        objective_improvement = None
        objective_threshold = None
        objective_improved = False
        plateau_streak = int(current_plateau_streak)
    elif previous_best is None:
        best_objective = current_objective
        objective_improvement = None
        objective_threshold = None
        objective_improved = True
        plateau_streak = 0
    else:
        objective_threshold = max(
            min_abs_improvement,
            min_rel_improvement * max(abs(previous_best), 1e-12),
        )
        objective_improvement = previous_best - current_objective
        objective_improved = bool(objective_improvement > objective_threshold)
        best_objective = current_objective if objective_improved else previous_best
        plateau_streak = 0 if objective_improved else int(current_plateau_streak) + 1

    label_debug = update_metrics.get("label_debug", {})
    fit_metrics = update_metrics.get("fit_metrics", {})
    if not isinstance(label_debug, dict):
        label_debug = {}
    if not isinstance(fit_metrics, dict):
        fit_metrics = {}

    teacher_mean_improvement = _finite_or_none(
        label_debug.get("mean_objective_improvement")
    )
    teacher_max_delta_k = _finite_or_none(label_debug.get("max_abs_delta_K_target"))
    teacher_max_delta_d = _finite_or_none(label_debug.get("max_abs_delta_D_target"))
    teacher_fit_rmse = _finite_or_none(fit_metrics.get("weighted_rmse_mean"))

    teacher_improvement_hit = (
        teacher_mean_improvement is not None
        and teacher_mean_improvement <= float(args.teacher_mean_improvement_threshold)
    )
    teacher_delta_hit = (
        teacher_max_delta_k is not None
        and teacher_max_delta_d is not None
        and teacher_max_delta_k <= float(args.teacher_max_delta_K_threshold)
        and teacher_max_delta_d <= float(args.teacher_max_delta_D_threshold)
    )
    fit_hit = (
        teacher_fit_rmse is not None
        and teacher_fit_rmse <= float(args.teacher_fit_weighted_rmse_threshold)
    )
    objective_plateau_hit = bool(plateau_streak >= patience)
    stop = bool(
        objective_plateau_hit
        and teacher_improvement_hit
        and teacher_delta_hit
        and fit_hit
    )

    return {
        "enabled": True,
        "stop": stop,
        "patience": patience,
        "current_objective_mean": current_objective,
        "previous_best_objective_mean": previous_best,
        "best_objective_mean": best_objective,
        "objective_improvement": objective_improvement,
        "objective_improvement_threshold": objective_threshold,
        "objective_improved": objective_improved,
        "objective_plateau_streak": int(plateau_streak),
        "objective_plateau_hit": objective_plateau_hit,
        "teacher_mean_objective_improvement": teacher_mean_improvement,
        "teacher_mean_improvement_threshold": float(
            args.teacher_mean_improvement_threshold
        ),
        "teacher_improvement_hit": teacher_improvement_hit,
        "teacher_max_abs_delta_K_target": teacher_max_delta_k,
        "teacher_max_delta_K_threshold": float(args.teacher_max_delta_K_threshold),
        "teacher_max_abs_delta_D_target": teacher_max_delta_d,
        "teacher_max_delta_D_threshold": float(args.teacher_max_delta_D_threshold),
        "teacher_delta_hit": teacher_delta_hit,
        "teacher_fit_weighted_rmse_mean": teacher_fit_rmse,
        "teacher_fit_weighted_rmse_threshold": float(
            args.teacher_fit_weighted_rmse_threshold
        ),
        "fit_hit": fit_hit,
    }


def main():
    args = parse_args()
    resolve_paths(args)
    if int(args.rollouts_per_update) <= 0:
        raise ValueError("`rollouts_per_update` must be positive.")
    if int(args.cluster_rollouts) <= 0:
        raise ValueError("`cluster_rollouts` must be positive.")
    if int(args.eval_rollouts) <= 0:
        raise ValueError("`eval_rollouts` must be positive.")
    if int(args.convergence_patience) <= 0:
        raise ValueError("`convergence_patience` must be positive.")
    args.vise_pose_xy_random_radius = max(
        float(args.vise_pose_xy_random_radius),
        0.0,
    )
    for option_name in [
        "objective_min_abs_improvement",
        "objective_min_rel_improvement",
        "teacher_mean_improvement_threshold",
        "teacher_max_delta_K_threshold",
        "teacher_max_delta_D_threshold",
        "teacher_fit_weighted_rmse_threshold",
        "acceptance_max_abs_regression",
        "acceptance_max_rel_regression",
    ]:
        if float(getattr(args, option_name)) < 0.0:
            raise ValueError(f"`{option_name}` must be non-negative.")
    if bool(args.enable_policy_update) and int(args.max_updates) <= 0:
        raise ValueError(
            "`max_updates` must be positive when policy update is enabled."
        )
    if bool(args.enable_policy_update) and not bool(args.enable_rbf_correction):
        raise ValueError(
            "Policy update currently consumes rbf_input_samples.csv, but "
            "--no-enable-rbf-correction writes cluster/shadow samples to "
            "rbf_input_samples_shadow.csv. Use --enable-rbf-correction for "
            "on-policy updates, or --no-enable-policy-update for cluster-only "
            "sampling."
        )
    args.result_dir.mkdir(parents=True, exist_ok=True)
    args.auto_dir.mkdir(parents=True, exist_ok=True)
    args.latest_dir.mkdir(parents=True, exist_ok=True)

    if args.fresh:
        for stale_path in [args.state_path, args.finetune_state_path]:
            if stale_path.exists():
                stale_path.unlink()

    start_config_path, source_payload, rbf_payload = load_start_config(args)
    current_weights = np.asarray(rbf_payload["weights"], dtype=np.float64)
    if start_config_path is None or bool(getattr(args, "start_config_expanded_parameters", False)):
        args.current_config_path = args.latest_config_path
        write_rbf_config(
            path=args.current_config_path,
            source_payload=source_payload,
            rbf_payload=rbf_payload,
            weights=current_weights,
            metadata_updates={
                "generated_by": "demo/demo_auto_run_rbf_onpolicy_paper.py",
                "generated_at": now_string(),
                "source": (
                    "expanded_start_rbf_config"
                    if start_config_path is not None
                    else "builtin_default_rbf_config"
                ),
                "original_start_config_path": (
                    None if start_config_path is None else str(start_config_path)
                ),
            },
        )
    else:
        args.current_config_path = Path(start_config_path)

    state = load_json_or_default(args.state_path, {}) if not args.fresh else {}
    if bool(args.enable_policy_update):
        start_update = int(state.get("update", 0)) + 1 if state else 1
        end_update = int(args.max_updates)
    else:
        start_update = int(state.get("cluster_batch", 0)) + 1 if state else 1
        end_update = start_update

    print("paper auto-run mode: one process, one RLEnv_Rbf_Comp2 residual instance")
    print(f"base_config={format_config_source(start_config_path)}")
    print(f"result_dir={args.result_dir}")
    print(f"auto_dir={args.auto_dir}")
    print(f"csv_path={args.csv_path}")
    print(f"finetune_script={Path(finetune_paper.__file__).resolve()}")
    print(f"enable_rbf_correction={args.enable_rbf_correction}")
    print(f"rbf_use_feature_normalization={args.rbf_use_feature_normalization}")
    print(f"parameter_scope={args.parameter_scope}")
    print(f"vise_pose_xy_random_radius={float(args.vise_pose_xy_random_radius):.6f}")
    print(f"eval_only={args.eval_only}")
    if bool(args.eval_only):
        print(f"eval_config={args.eval_config}")
        print(f"eval_rollouts={args.eval_rollouts}")
    print(f"enable_policy_update={args.enable_policy_update}")
    print(f"rollouts_per_update={args.rollouts_per_update}")
    if not bool(args.enable_policy_update):
        print(f"cluster_rollouts={args.cluster_rollouts}")
        print("cluster-only sampling: paper finetune will be skipped")

    env = None
    policy = None
    rollout = load_rollout_demo()
    args.nominal_vise_pose_w = [
        float(value)
        for value in np.asarray(rollout.ENV_CONFIG["vise_pose_w"], dtype=np.float64).reshape(7)
    ]
    if not args.dry_run:
        env_config, loaded_rbf_config_path = build_runtime_env_config(
            args,
            args.current_config_path,
        )
        args.nominal_vise_pose_w = [
            float(value)
            for value in np.asarray(env_config["vise_pose_w"], dtype=np.float64).reshape(7)
        ]
        env = rollout.RLEnv_Rbf_Comp(rollout.get_data_path, config=env_config)
        policy = rollout.build_policy_from_env(env, rollout.ACTOR_PATH)
        print(f"runtime_rbf_config={loaded_rbf_config_path}")
        print(f"actor_path={rollout.ACTOR_PATH}")

    if bool(args.eval_only):
        run_eval_only_mode(
            args=args,
            env=env,
            policy=policy,
            current_weights=current_weights,
            start_config_path=start_config_path,
        )
        return

    latest_objective_mean = state.get("last_objective_mean")
    best_objective_mean = state.get("best_objective_mean")
    objective_plateau_streak = int(state.get("objective_plateau_streak", 0))
    accepted_objective_mean = state.get("accepted_objective_mean")
    pending_candidate = state.get("pending_candidate")
    if (
        bool(args.enable_policy_update)
        and bool(args.enable_update_acceptance)
        and not args.dry_run
    ):
        ensure_accepted_config(args, args.current_config_path)
    try:
        for update_idx in range(start_update, end_update + 1):
            rollout_count = get_rollout_count_for_current_mode(args)
            if bool(args.enable_policy_update):
                update_dir = args.auto_dir / f"update_{update_idx:04d}"
                loop_label = f"update {update_idx}/{args.max_updates}"
                rollout_label = f"paper_update{update_idx:04d}"
            else:
                update_dir = args.auto_dir / f"cluster_sample_{update_idx:04d}"
                loop_label = f"cluster sample {update_idx}"
                rollout_label = f"cluster_sample{update_idx:04d}"
            update_dir.mkdir(parents=True, exist_ok=True)
            rollout_results = []
            rng_seed_offset = 0 if bool(args.enable_policy_update) else 1_000_003
            rng = np.random.default_rng(
                int(args.random_seed) + rng_seed_offset + int(update_idx) * 1009
            )

            next_rollout_idx = 1
            finetune_data_volume = {}
            while True:
                batch_start_idx = next_rollout_idx
                batch_end_idx = batch_start_idx + int(rollout_count) - 1
                print(
                    f"\n[{loop_label}] collect rollouts "
                    f"{batch_start_idx}-{batch_end_idx} with current W"
                )
                for rollout_idx in range(batch_start_idx, batch_end_idx + 1):
                    reset_pose = sample_pre_rl_random_pose(rng)
                    vise_pose_list, vise_xy_offset = prepare_vise_pose_for_rollout(
                        args=args,
                        env=env,
                        rng=rng,
                        reset_pose=reset_pose,
                    )
                    print(
                        f"[{loop_label} rollout {rollout_idx}] "
                        f"vise_xy=({vise_pose_list[0]:.6f}, {vise_pose_list[1]:.6f}) | "
                        f"offset=({vise_xy_offset[0]:+.6f}, {vise_xy_offset[1]:+.6f})"
                    )
                    try:
                        result = evaluate_candidate_in_process(
                            args=args,
                            env=env,
                            policy=policy,
                            candidate_dir=args.result_dir,
                            label=rollout_label,
                            eval_idx=rollout_idx,
                            reset_pose=reset_pose,
                            weights=current_weights,
                        )
                    except Exception as exc:  # noqa: BLE001
                        if not args.keep_going_on_rollout_failure:
                            raise
                        result = {
                            "label": rollout_label,
                            "eval_idx": int(rollout_idx),
                            "success": False,
                            "objective_score": float(args.failure_objective),
                            "objective_source": "rollout_exception",
                            "new_run_ids": [],
                            "error": repr(exc),
                        }
                        print(f"[rollout {rollout_idx}] failed: {result['error']}")
                    rollout_results.append(result)
                next_rollout_idx = batch_end_idx + 1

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
                finetune_data_volume = (
                    compute_finetune_data_volume(args)
                    if bool(args.enable_policy_update) and not args.dry_run
                    else {}
                )
                atomic_write_json(
                    update_dir / "rollout_results.json",
                    {
                        "update": int(update_idx),
                        "vise_pose_xy_randomization": {
                            "radius": float(args.vise_pose_xy_random_radius),
                            "sampling": "uniform_disk",
                            "nominal_vise_pose_w": list(args.nominal_vise_pose_w),
                        },
                        "new_run_ids": new_run_ids,
                        "objective_mean_before_update": objective_mean_before,
                        "failure_reasons": failure_reasons,
                        "finetune_data_volume": finetune_data_volume,
                        "rollouts": rollout_results,
                    },
                )

                print(
                    f"[{loop_label}] collected runs={len(new_run_ids)} | "
                    f"J_mean={format_objective(objective_mean_before)} | "
                    f"failures={failure_reasons or 'none'}"
                )

                if (
                    args.dry_run
                    or not bool(args.enable_policy_update)
                    or not finetune_data_volume
                ):
                    break

                data_ready, data_reason = finetune_data_volume_satisfied(
                    finetune_data_volume
                )
                if data_ready:
                    print(
                        f"[{loop_label}] finetune data ready | "
                        f"{describe_finetune_data_volume_short(finetune_data_volume)}"
                    )
                    break

                print(
                    f"[{loop_label}] continue sampling before finetune | "
                    f"{describe_finetune_data_volume_short(finetune_data_volume)} | "
                    f"{data_reason}"
                )

            acceptance_decision = {"enabled": bool(args.enable_update_acceptance), "status": "not_pending"}
            if bool(args.enable_policy_update) and not args.dry_run:
                acceptance_decision = evaluate_pending_candidate_acceptance(
                    args,
                    pending_candidate=pending_candidate,
                    objective_mean=objective_mean_before,
                    new_run_ids=new_run_ids,
                )
                acceptance_status = str(acceptance_decision.get("status", "not_pending"))
                if acceptance_status.startswith("accepted"):
                    copy_config(args.current_config_path, args.accepted_config_path)
                    accepted_objective_mean = _finite_or_none(objective_mean_before)
                    pending_candidate = None
                    print(
                        f"[{loop_label}] candidate accepted | "
                        f"J={format_objective(objective_mean_before)} | "
                        f"reference={format_objective(acceptance_decision.get('reference_objective_mean'))}"
                    )
                elif acceptance_status == "rejected":
                    previous_accepted_path = Path(
                        str(acceptance_decision.get("previous_accepted_config_path") or args.accepted_config_path)
                    )
                    if not previous_accepted_path.exists():
                        previous_accepted_path = args.accepted_config_path
                    if previous_accepted_path.exists():
                        copy_config(previous_accepted_path, args.latest_config_path)
                        copy_config(previous_accepted_path, args.finetune_output_path)
                        args.current_config_path = args.latest_config_path
                        current_weights = read_current_weights(args.current_config_path)
                        if env is not None:
                            set_env_rbf_weights(
                                env,
                                current_weights,
                                apply_to_control=args.enable_rbf_correction,
                            )
                    mark_run_ids_as_processed(
                        args.finetune_state_path,
                        new_run_ids,
                        reason="candidate_rejected_by_rollout_acceptance",
                    )
                    pending_candidate = None
                    print(
                        f"[{loop_label}] candidate rejected and rolled back | "
                        f"J={format_objective(objective_mean_before)} | "
                        f"reference={format_objective(acceptance_decision.get('reference_objective_mean'))} | "
                        f"regression={acceptance_decision.get('objective_regression')} | "
                        f"threshold={acceptance_decision.get('objective_regression_threshold')}"
                    )
                elif accepted_objective_mean is None:
                    accepted_objective_mean = _finite_or_none(objective_mean_before)
                    ensure_accepted_config(args, args.current_config_path)

            if args.dry_run:
                finetune_result = {"returncode": 0, "error": None, "dry_run": True}
                update_metrics = {}
                objective_mean_after = objective_mean_before
            elif str(acceptance_decision.get("status")) == "rejected":
                finetune_result = {
                    "returncode": 0,
                    "error": None,
                    "skipped": True,
                    "reason": "candidate_rejected_and_rolled_back",
                    "acceptance_decision": acceptance_decision,
                }
                atomic_write_json(update_dir / "finetune_result.json", finetune_result)
                update_metrics = {}
                objective_mean_after = accepted_objective_mean
            elif not bool(args.enable_policy_update):
                finetune_result = {
                    "returncode": 0,
                    "error": None,
                    "skipped": True,
                    "reason": "policy_update_disabled",
                }
                atomic_write_json(update_dir / "finetune_result.json", finetune_result)
                update_metrics = {}
                objective_mean_after = objective_mean_before
                for csv_path in candidate_csv_paths(args.result_dir):
                    copy_if_exists(csv_path, update_dir / csv_path.name)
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
                        "last_finetune_data_volume": finetune_data_volume,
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
                if bool(args.enable_update_acceptance):
                    copy_if_exists(args.finetune_output_path, args.latest_config_path)
                    pending_candidate = {
                        "generated_at": now_string(),
                        "generated_update": int(update_idx),
                        "candidate_config_path": str(args.latest_config_path),
                        "previous_accepted_config_path": str(args.accepted_config_path),
                        "reference_objective_mean": accepted_objective_mean,
                    }

            latest_objective_mean = objective_mean_after
            active_config_path = (
                args.latest_config_path
                if bool(args.enable_policy_update)
                else args.current_config_path
            )
            if bool(args.enable_policy_update) and not args.dry_run:
                convergence_stop = evaluate_optimizer_teacher_convergence_stop(
                    args,
                    update_metrics=update_metrics,
                    latest_objective_mean=latest_objective_mean,
                    previous_best_objective=best_objective_mean,
                    current_plateau_streak=objective_plateau_streak,
                )
                objective_plateau_streak = int(
                    convergence_stop["objective_plateau_streak"]
                )
                best_objective_mean = convergence_stop["best_objective_mean"]
            else:
                convergence_stop = {
                    "enabled": False,
                    "stop": False,
                    "objective_plateau_streak": 0,
                    "best_objective_mean": best_objective_mean,
                }
                objective_plateau_streak = 0
            state_payload = {
                "updated_at": now_string(),
                "status": "running" if bool(args.enable_policy_update) else "stopped",
                "update": (
                    int(update_idx)
                    if bool(args.enable_policy_update)
                    else int(state.get("update", 0))
                ),
                "cluster_batch": (
                    int(update_idx)
                    if not bool(args.enable_policy_update)
                    else int(state.get("cluster_batch", 0))
                ),
                "latest_config_path": str(active_config_path),
                "finetune_output_path": str(args.finetune_output_path),
                "finetune_state_path": str(args.finetune_state_path),
                "last_new_run_ids": new_run_ids,
                "last_objective_mean": latest_objective_mean,
                "best_objective_mean": best_objective_mean,
                "accepted_objective_mean": accepted_objective_mean,
                "accepted_config_path": str(args.accepted_config_path),
                "pending_candidate": pending_candidate,
                "last_acceptance_decision": acceptance_decision,
                "last_update_metrics": update_metrics,
                "last_finetune_data_volume": finetune_data_volume,
                "convergence_stop": convergence_stop,
                "objective_plateau_streak": int(objective_plateau_streak),
                "enable_rbf_correction": bool(args.enable_rbf_correction),
                "enable_policy_update": bool(args.enable_policy_update),
                "enable_update_acceptance": bool(args.enable_update_acceptance),
                "acceptance_max_abs_regression": float(args.acceptance_max_abs_regression),
                "acceptance_max_rel_regression": float(args.acceptance_max_rel_regression),
                "rollouts_per_update": int(args.rollouts_per_update),
                "cluster_rollouts": int(args.cluster_rollouts),
                "convergence_patience": int(args.convergence_patience),
                "objective_min_abs_improvement": float(
                    args.objective_min_abs_improvement
                ),
                "objective_min_rel_improvement": float(
                    args.objective_min_rel_improvement
                ),
                "teacher_mean_improvement_threshold": float(
                    args.teacher_mean_improvement_threshold
                ),
                "teacher_max_delta_K_threshold": float(
                    args.teacher_max_delta_K_threshold
                ),
                "teacher_max_delta_D_threshold": float(
                    args.teacher_max_delta_D_threshold
                ),
                "teacher_fit_weighted_rmse_threshold": float(
                    args.teacher_fit_weighted_rmse_threshold
                ),
                "last_rollouts_collected": int(len(rollout_results)),
                "vise_pose_xy_randomization": {
                    "radius": float(args.vise_pose_xy_random_radius),
                    "sampling": "uniform_disk",
                    "nominal_vise_pose_w": list(args.nominal_vise_pose_w),
                },
                "base_config_path": format_config_source(args.base_config_path),
                "start_config_path": format_config_source(start_config_path),
                "runner": "in_process_paper_auto_run",
            }
            if not bool(args.enable_policy_update):
                state_payload["stop_reason"] = (
                    "cluster-only sampling complete: "
                    f"{int(rollout_count)} rollouts"
                )
            atomic_write_json(args.state_path, state_payload)
            write_summary_row(
                args.summary_log_path,
                {
                    "update": int(update_idx),
                    "rollouts": int(len(rollout_results)),
                    "new_run_ids": " ".join(new_run_ids),
                    "objective_mean_before_update": format_objective(objective_mean_before),
                    "objective_mean_after_update": format_objective(objective_mean_after),
                    "finetune_status": (
                        "skipped_policy_update_disabled"
                        if not bool(args.enable_policy_update)
                        else "skipped_candidate_rejected"
                        if str(acceptance_decision.get("status")) == "rejected"
                        else "ok" if int(finetune_result["returncode"]) == 0 else "failed"
                    ),
                    "acceptance_status": acceptance_decision.get("status", ""),
                    "acceptance_reference_objective": format_objective(
                        acceptance_decision.get("reference_objective_mean")
                    )
                    if acceptance_decision.get("reference_objective_mean") is not None
                    else "",
                    "acceptance_regression": acceptance_decision.get(
                        "objective_regression",
                        "",
                    ),
                    "acceptance_threshold": acceptance_decision.get(
                        "objective_regression_threshold",
                        "",
                    ),
                    "delta_weight_l2_norm": update_metrics.get("delta_weight_l2_norm", ""),
                    "max_abs_weight_step": update_metrics.get("max_abs_weight_step", ""),
                    "teacher_mean_improvement": convergence_stop.get(
                        "teacher_mean_objective_improvement",
                        "",
                    ),
                    "teacher_max_delta_K": convergence_stop.get(
                        "teacher_max_abs_delta_K_target",
                        "",
                    ),
                    "teacher_max_delta_D": convergence_stop.get(
                        "teacher_max_abs_delta_D_target",
                        "",
                    ),
                    "teacher_fit_rmse": convergence_stop.get(
                        "teacher_fit_weighted_rmse_mean",
                        "",
                    ),
                    "objective_plateau_streak": convergence_stop.get(
                        "objective_plateau_streak",
                        "",
                    ),
                    "failure_reasons": failure_reasons,
                    "latest_config_path": str(active_config_path),
                },
            )
            if not bool(args.enable_policy_update):
                print(
                    f"[{loop_label}] policy update skipped | "
                    f"reason=policy_update_disabled | "
                    f"J={format_objective(objective_mean_after)}"
                )
                print(f"停止：{state_payload['stop_reason']}")
                break
            else:
                if str(acceptance_decision.get("status")) == "rejected":
                    print(
                        f"[update {update_idx}] candidate rollback complete | "
                        f"active_J={format_objective(objective_mean_after)} | "
                        f"plateau={objective_plateau_streak}/{int(args.convergence_patience)}"
                    )
                else:
                    print(
                        f"[update {update_idx}] finetune ok | "
                        f"J_after={format_objective(objective_mean_after)} | "
                        f"delta_w={update_metrics.get('delta_weight_l2_norm', 'n/a')} | "
                        f"max_step={update_metrics.get('max_abs_weight_step', 'n/a')} | "
                        f"K_step={update_metrics.get('max_abs_stiffness_weight_step', 'n/a')} | "
                        f"D_step={update_metrics.get('max_abs_damping_weight_step', 'n/a')} | "
                        f"teacher_improve={convergence_stop.get('teacher_mean_objective_improvement', 'n/a')} | "
                        f"teacher_K={convergence_stop.get('teacher_max_abs_delta_K_target', 'n/a')} | "
                        f"teacher_D={convergence_stop.get('teacher_max_abs_delta_D_target', 'n/a')} | "
                        f"fit_rmse={convergence_stop.get('teacher_fit_weighted_rmse_mean', 'n/a')} | "
                        f"plateau={objective_plateau_streak}/{int(args.convergence_patience)}"
                    )

            if bool(convergence_stop.get("stop", False)):
                state_payload["status"] = "stopped"
                state_payload["stop_reason"] = (
                    "optimizer-teacher convergence reached: "
                    f"objective plateau {int(convergence_stop['objective_plateau_streak'])}/"
                    f"{int(args.convergence_patience)}, "
                    "teacher_mean_improvement="
                    f"{float(convergence_stop['teacher_mean_objective_improvement']):.6g} <= "
                    f"{float(args.teacher_mean_improvement_threshold):.6g}, "
                    "teacher_max_abs_delta_K="
                    f"{float(convergence_stop['teacher_max_abs_delta_K_target']):.6g} <= "
                    f"{float(args.teacher_max_delta_K_threshold):.6g}, "
                    "teacher_max_abs_delta_D="
                    f"{float(convergence_stop['teacher_max_abs_delta_D_target']):.6g} <= "
                    f"{float(args.teacher_max_delta_D_threshold):.6g}, "
                    "fit_weighted_rmse="
                    f"{float(convergence_stop['teacher_fit_weighted_rmse_mean']):.6g} <= "
                    f"{float(args.teacher_fit_weighted_rmse_threshold):.6g}"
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
