import copy
import contextlib
import io
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy

import old_method.demo_auto_train_rbf_onpolicy_spsa as train
import demo_reset_pre_rl as reset_demo


PROJECT_ROOT = train.PROJECT_ROOT

# Auto-run SPSA hyperparameters. These defaults are intentionally local to this
# in-process runner, so tuning this file does not silently change the subprocess
# based auto-train script.
DEFAULT_RBF_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_spsa_res_1"
DEFAULT_SPSA_DIR = DEFAULT_RBF_RESULT_DIR / "auto_run_spsa"
DEFAULT_RESET_SCRIPT = PROJECT_ROOT / "demo" / "demo_reset_pre_rl.py"
DEFAULT_SAMPLE_SCRIPT = PROJECT_ROOT / "demo" / "demo_rl_policy_run_rbf_comp2.py"
DEFAULT_ENABLE_RBF_CORRECTION = True  # False is equivalent to --no-enable-rbf-correction.
DEFAULT_RBF_USE_FEATURE_NORMALIZATION = True  # False makes feature_scales all ones.

DEFAULT_MAX_LOOPS = 50
DEFAULT_MAX_ITERATIONS = 20
DEFAULT_EVALS_PER_CANDIDATE = 8
DEFAULT_PARAMETER_SCOPE = "full_12d"
DEFAULT_SPSA_MODE = "contact_topk_basis"  # "full_weight", "low_dim", "contact_topk_basis"
DEFAULT_CONTACT_TOP_K_BASIS = 4
DEFAULT_CONTACT_OUTPUT_MODE = "full_12d"  # "group_4d" or "full_12d"

DEFAULT_LEARNING_RATE = 0.003
DEFAULT_PERTURBATION_SCALE = 0.02
DEFAULT_STABILITY_CONSTANT = 5.0
DEFAULT_ALPHA = 0.602
DEFAULT_GAMMA = 0.101
DEFAULT_MAX_ABS_WEIGHT_UPDATE = 0.015
DEFAULT_FAILURE_OBJECTIVE = 1.0e2
DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY = 50.0
DEFAULT_CURRENT_BASELINE_EVALS = 4
DEFAULT_CURRENT_BASELINE_ACCEPT_MARGIN = 0.25
DEFAULT_RANDOM_SEED = 7

DEFAULT_PRE_RESET_SLEEP_SEC = 2.0
DEFAULT_SLEEP_BETWEEN_STEPS_SEC = 1.0
DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS = 2
DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC = 5.0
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

CONFIG_FILENAME = train.CONFIG_FILENAME
CSV_FILENAMES = train.CSV_FILENAMES
DEFAULT_BASE_CONFIG_FILENAMES = (
    "rbf_weight_onpolicy_next.json",
    "rbf_weight_init_supervised.json",
    "rbf_cluster_config.json",
)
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
rollout_demo = None


def load_rollout_demo():
    global rollout_demo
    if rollout_demo is None:
        import demo_rl_policy_run_rbf_comp2 as loaded_rollout_demo

        rollout_demo = loaded_rollout_demo
    return rollout_demo


def apply_local_defaults_to_train_parser() -> None:
    train.DEFAULT_RBF_RESULT_DIR = DEFAULT_RBF_RESULT_DIR
    train.DEFAULT_SPSA_DIR = DEFAULT_SPSA_DIR
    train.DEFAULT_RESET_SCRIPT = DEFAULT_RESET_SCRIPT
    train.DEFAULT_SAMPLE_SCRIPT = DEFAULT_SAMPLE_SCRIPT
    train.DEFAULT_MAX_ITERATIONS = DEFAULT_MAX_ITERATIONS
    train.DEFAULT_EVALS_PER_CANDIDATE = DEFAULT_EVALS_PER_CANDIDATE
    train.DEFAULT_ENABLE_RBF_CORRECTION = DEFAULT_ENABLE_RBF_CORRECTION
    train.DEFAULT_PARAMETER_SCOPE = DEFAULT_PARAMETER_SCOPE
    train.DEFAULT_SPSA_MODE = DEFAULT_SPSA_MODE
    train.DEFAULT_CONTACT_TOP_K_BASIS = DEFAULT_CONTACT_TOP_K_BASIS
    train.DEFAULT_CONTACT_OUTPUT_MODE = DEFAULT_CONTACT_OUTPUT_MODE
    train.DEFAULT_LEARNING_RATE = DEFAULT_LEARNING_RATE
    train.DEFAULT_PERTURBATION_SCALE = DEFAULT_PERTURBATION_SCALE
    train.DEFAULT_STABILITY_CONSTANT = DEFAULT_STABILITY_CONSTANT
    train.DEFAULT_ALPHA = DEFAULT_ALPHA
    train.DEFAULT_GAMMA = DEFAULT_GAMMA
    train.DEFAULT_MAX_ABS_WEIGHT_UPDATE = DEFAULT_MAX_ABS_WEIGHT_UPDATE
    train.DEFAULT_FAILURE_OBJECTIVE = DEFAULT_FAILURE_OBJECTIVE
    train.DEFAULT_RANDOM_SEED = DEFAULT_RANDOM_SEED
    train.DEFAULT_PRE_RESET_SLEEP_SEC = DEFAULT_PRE_RESET_SLEEP_SEC
    train.DEFAULT_SLEEP_BETWEEN_STEPS_SEC = DEFAULT_SLEEP_BETWEEN_STEPS_SEC
    train.DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS = DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS
    train.DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC = (
        DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC
    )


def parse_bool_text(raw_value) -> bool:
    normalized = str(raw_value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Expected boolean text, got {raw_value!r}.")


def parse_args():
    original_argv = list(sys.argv)
    cleaned_argv = [original_argv[0]]
    max_loops = DEFAULT_MAX_LOOPS
    rbf_use_feature_normalization = DEFAULT_RBF_USE_FEATURE_NORMALIZATION
    wrench_limit_objective_penalty = DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY
    current_baseline_evals = DEFAULT_CURRENT_BASELINE_EVALS
    current_baseline_accept_margin = DEFAULT_CURRENT_BASELINE_ACCEPT_MARGIN
    idx = 1
    while idx < len(original_argv):
        item = original_argv[idx]
        if item == "--max-loops":
            if idx + 1 >= len(original_argv):
                raise ValueError("--max-loops requires an integer value.")
            max_loops = int(original_argv[idx + 1])
            idx += 2
            continue
        if item.startswith("--max-loops="):
            max_loops = int(item.split("=", 1)[1])
            idx += 1
            continue
        if item == "--wrench-limit-objective-penalty":
            if idx + 1 >= len(original_argv):
                raise ValueError("--wrench-limit-objective-penalty requires a float value.")
            wrench_limit_objective_penalty = float(original_argv[idx + 1])
            idx += 2
            continue
        if item.startswith("--wrench-limit-objective-penalty="):
            wrench_limit_objective_penalty = float(item.split("=", 1)[1])
            idx += 1
            continue
        if item == "--current-baseline-evals":
            if idx + 1 >= len(original_argv):
                raise ValueError("--current-baseline-evals requires an integer value.")
            current_baseline_evals = int(original_argv[idx + 1])
            idx += 2
            continue
        if item.startswith("--current-baseline-evals="):
            current_baseline_evals = int(item.split("=", 1)[1])
            idx += 1
            continue
        if item == "--current-baseline-accept-margin":
            if idx + 1 >= len(original_argv):
                raise ValueError("--current-baseline-accept-margin requires a float value.")
            current_baseline_accept_margin = float(original_argv[idx + 1])
            idx += 2
            continue
        if item.startswith("--current-baseline-accept-margin="):
            current_baseline_accept_margin = float(item.split("=", 1)[1])
            idx += 1
            continue
        if item == "--rbf-use-feature-normalization":
            rbf_use_feature_normalization = True
            idx += 1
            continue
        if item == "--no-rbf-use-feature-normalization":
            rbf_use_feature_normalization = False
            idx += 1
            continue
        if item.startswith("--rbf-use-feature-normalization="):
            rbf_use_feature_normalization = parse_bool_text(item.split("=", 1)[1])
            idx += 1
            continue
        cleaned_argv.append(item)
        idx += 1

    try:
        sys.argv = cleaned_argv
        args = train.parse_args()
    finally:
        sys.argv = original_argv
    args.max_loops = int(max_loops)
    args.rbf_use_feature_normalization = bool(rbf_use_feature_normalization)
    args.wrench_limit_objective_penalty = max(
        float(wrench_limit_objective_penalty),
        0.0,
    )
    args.current_baseline_evals = max(int(current_baseline_evals), 0)
    args.current_baseline_accept_margin = max(
        float(current_baseline_accept_margin),
        0.0,
    )
    return args


def resolve_paths(args) -> None:
    args.result_dir = Path(args.result_dir)
    if Path(args.spsa_dir) == DEFAULT_SPSA_DIR:
        args.spsa_dir = args.result_dir / "auto_run_spsa"
    else:
        args.spsa_dir = Path(args.spsa_dir)
    args.state_path = args.spsa_dir / "spsa_state.json"
    args.summary_log_path = args.spsa_dir / "spsa_summary.csv"
    args.latest_config_path = args.spsa_dir / "latest" / CONFIG_FILENAME
    args.best_config_path = args.spsa_dir / "best" / CONFIG_FILENAME
    args.base_config_path = resolve_base_config_path(args)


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

    if feature_dim == 12:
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
    else:
        base_widths = np.ones(feature_dim, dtype=np.float64) * 2.0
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
        return train.load_rbf_config(start_config_path)

    rbf_config = build_builtin_default_rbf_config(args)
    source_payload = {
        "rbf_admittance_compensation": rbf_config,
        "metadata": {
            "generated_by": "demo/demo_auto_run_rbf_onpolicy_spsa2.py",
            "generated_at": train.now_string(),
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
    return source_payload, train.ensure_rbf_arrays(rbf_config)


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
            print(
                f"[{result['label']}] reset failed: {result['error']}"
            )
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
    rows_before = train.read_rows_by_run(csv_paths)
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
                f"J={train.format_objective(result['objective_score'])} | "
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
            f"polluting SPSA objective. label={label}, eval_idx={eval_idx}, "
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

    rows_after = train.read_rows_by_run(csv_paths)
    new_run_ids = sorted(set(rows_after) - run_ids_before)
    objective_score = train.compute_objective_for_runs(rows_after, new_run_ids)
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
            f"J={train.format_objective(result['objective_score'])} | "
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


def summarize_failure_reasons(eval_result: dict) -> str:
    reasons = [
        describe_failure_reason(item)
        for item in eval_result.get("evals", [])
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


def evaluate_candidate_repeated_in_process(
    *,
    args,
    env,
    policy,
    candidate_dir: Path,
    label: str,
    reset_poses: list[dict],
    weights: np.ndarray,
    eval_count: int | None = None,
) -> dict:
    if eval_count is None:
        eval_count = int(args.evals_per_candidate)
    eval_count = max(0, min(int(eval_count), len(reset_poses)))
    if eval_count <= 0:
        raise ValueError("`eval_count` must be positive for candidate evaluation.")
    results = [
        evaluate_candidate_in_process(
            args=args,
            env=env,
            policy=policy,
            candidate_dir=candidate_dir,
            label=label,
            eval_idx=eval_idx,
            reset_pose=reset_poses[eval_idx - 1],
            weights=weights,
        )
        for eval_idx in range(1, eval_count + 1)
    ]
    objective_scores = [float(item["objective_score"]) for item in results]
    success_values = [float(item["success"]) for item in results]
    return {
        "label": label,
        "eval_count": int(eval_count),
        "objective_score": float(np.mean(objective_scores)),
        "success_rate": float(np.mean(success_values)),
        "failure_reasons": summarize_failure_reasons({"evals": results}),
        "evals": results,
    }


def mean_objective_for_first_evals(eval_result: dict, eval_count: int) -> float:
    evals = list(eval_result.get("evals", []))[: int(eval_count)]
    if not evals:
        return float("inf")
    return float(np.mean([float(item["objective_score"]) for item in evals]))


def success_rate_for_first_evals(eval_result: dict, eval_count: int) -> float:
    evals = list(eval_result.get("evals", []))[: int(eval_count)]
    if not evals:
        return 0.0
    return float(np.mean([float(item.get("success", False)) for item in evals]))


def append_shadow_collect_summary(log_path: Path, row: dict) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "loop",
        "objective",
        "objective_source",
        "success",
        "reset_returncode",
        "sample_returncode",
        "failure_reason",
        "new_run_ids",
    ]
    write_header = not log_path.exists() or log_path.stat().st_size <= 0
    with log_path.open("a", encoding="utf-8", newline="") as file_obj:
        writer = train.csv.DictWriter(file_obj, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fieldnames})


def append_spsa2_summary(log_path: Path, row: dict) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "iteration",
        "objective_current",
        "objective_plus",
        "objective_minus",
        "objective_plus_baseline",
        "objective_minus_baseline",
        "success_rate_current",
        "success_rate_plus",
        "success_rate_minus",
        "baseline_eval_count",
        "baseline_accept_margin",
        "update_accepted",
        "update_skip_reason",
        "failure_reasons_current",
        "failure_reasons_plus",
        "failure_reasons_minus",
        "enable_rbf_correction",
        "spsa_mode",
        "optimized_dimensions",
        "accepted_direction",
        "ak",
        "ck",
        "gradient_l2",
        "proposed_update_l2",
        "proposed_update_max_abs",
        "update_l2",
        "update_max_abs",
        "best_objective",
    ]
    write_header = not log_path.exists() or log_path.stat().st_size <= 0
    if not write_header:
        with log_path.open("r", encoding="utf-8", newline="") as file_obj:
            existing_header = next(train.csv.reader(file_obj), [])
        if existing_header != fieldnames:
            backup_path = log_path.with_name(
                f"{log_path.stem}_backup_{time.strftime('%Y%m%d_%H%M%S')}{log_path.suffix}"
            )
            log_path.rename(backup_path)
            print(
                f"[warn] Existing SPSA summary header is incompatible; "
                f"backed up to {backup_path}"
            )
            write_header = True

    with log_path.open("a", encoding="utf-8", newline="") as file_obj:
        writer = train.csv.DictWriter(file_obj, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fieldnames})


def run_shadow_collect_mode(
    *,
    args,
    start_config_path: Path | None,
    current_weights: np.ndarray,
) -> None:
    print("shadow collect mode: RBF is computed/logged but not applied to control")
    print(f"base_config={format_config_source(start_config_path)}")
    print(f"max_loops={args.max_loops}")
    print(f"rbf_use_feature_normalization={args.rbf_use_feature_normalization}")
    print(f"shadow_csv={Path(args.result_dir) / 'rbf_input_samples_shadow.csv'}")

    env = None
    policy = None
    if not args.dry_run:
        rollout = load_rollout_demo()
        env_config, loaded_rbf_config_path = build_runtime_env_config(
            args,
            start_config_path,
        )
        env = rollout.RLEnv_Rbf_Comp(rollout.get_data_path, config=env_config)
        policy = rollout.build_policy_from_env(env, rollout.ACTOR_PATH)
        print(f"runtime_rbf_config={loaded_rbf_config_path}")
        print(f"actor_path={rollout.ACTOR_PATH}")

    summary_path = Path(args.result_dir) / "shadow_collect_summary.csv"
    try:
        for loop_idx in range(1, int(args.max_loops) + 1):
            rng = np.random.default_rng(
                int(args.random_seed) + 2_000_003 + int(loop_idx) * 1009
            )
            reset_pose = train.sample_pre_rl_random_pose(rng)
            result = evaluate_candidate_in_process(
                args=args,
                env=env,
                policy=policy,
                candidate_dir=Path(args.result_dir),
                label=f"shadow_loop{loop_idx:04d}",
                eval_idx=loop_idx,
                reset_pose=reset_pose,
                weights=current_weights,
            )
            failure_reason = describe_failure_reason(result)
            append_shadow_collect_summary(
                summary_path,
                {
                    "loop": int(loop_idx),
                    "objective": train.format_objective(result["objective_score"]),
                    "objective_source": result.get("objective_source", ""),
                    "success": int(bool(result.get("success", False))),
                    "reset_returncode": result.get("reset_returncode", ""),
                    "sample_returncode": result.get("sample_returncode", ""),
                    "failure_reason": failure_reason,
                    "new_run_ids": " ".join(result.get("new_run_ids", [])),
                },
            )
            failure_text = (
                f" | reason={failure_reason}"
                if not bool(result.get("success", False))
                else ""
            )
            print(
                f"shadow loop {loop_idx}/{args.max_loops} | "
                f"success={int(bool(result.get('success', False)))} | "
                f"J={train.format_objective(result['objective_score'])} | "
                f"source={result.get('objective_source')}"
                f"{failure_text}"
            )
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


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
    train.write_rbf_config(
        path=output_path,
        source_payload=source_payload,
        rbf_payload=rbf_payload,
        weights=weights,
        metadata_updates={
            "generated_by": "demo/demo_auto_run_rbf_onpolicy_spsa2.py",
            "generated_at": train.now_string(),
            "spsa_iteration": int(iteration),
            "spsa_candidate": candidate_name,
            "spsa_mode": args.spsa_mode,
            "spsa_ck": float(ck),
            "spsa_parameter_scope": args.parameter_scope,
            "contact_output_mode": args.contact_output_mode,
            "enable_rbf_correction": bool(args.enable_rbf_correction),
            "source_base_config": format_config_source(args.base_config_path),
        },
    )


def build_spsa_directions(args, source_payload, rbf_payload, current_weights):
    parameter_names = list(rbf_payload["parameter_names"])
    parameter_mask = train.build_parameter_mask(parameter_names, args.parameter_scope)
    weight_mask = train.build_weight_mask(current_weights, parameter_mask)
    spsa_direction_names = []
    spsa_direction_summary = []
    spsa_direction_matrices = None
    contact_basis_selection = None

    if args.spsa_mode == "low_dim":
        spsa_direction_names, spsa_direction_matrices = (
            train.build_low_dim_direction_matrices(
                current_weights,
                parameter_names,
                parameter_mask,
            )
        )
        spsa_direction_summary = [
            {"name": name, "basis_group": "all_basis", "output_group": name}
            for name in spsa_direction_names
        ]
        optimized_dimension_count = len(spsa_direction_names)
    elif args.spsa_mode == "contact_topk_basis":
        contact_top_basis_indices, contact_basis_selection = (
            train.select_contact_top_basis_indices(
                args=args,
                source_payload=source_payload,
                rbf_payload=rbf_payload,
            )
        )
        spsa_direction_summary, spsa_direction_matrices = (
            train.build_contact_topk_basis_direction_matrices(
                current_weights,
                parameter_names,
                parameter_mask,
                contact_top_basis_indices,
                args.contact_output_mode,
            )
        )
        spsa_direction_names = [str(item["name"]) for item in spsa_direction_summary]
        optimized_dimension_count = len(spsa_direction_names)
    else:
        optimized_dimension_count = int(np.sum(weight_mask))

    return {
        "parameter_names": parameter_names,
        "parameter_mask": parameter_mask,
        "weight_mask": weight_mask,
        "direction_names": spsa_direction_names,
        "direction_summary": spsa_direction_summary,
        "direction_matrices": spsa_direction_matrices,
        "contact_basis_selection": contact_basis_selection,
        "optimized_dimension_count": optimized_dimension_count,
    }


def main():
    apply_local_defaults_to_train_parser()
    args = parse_args()
    resolve_paths(args)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    if bool(args.enable_rbf_correction):
        args.spsa_dir.mkdir(parents=True, exist_ok=True)

    start_config_path = args.base_config_path
    if args.latest_config_path.exists() and not args.fresh:
        start_config_path = args.latest_config_path
    resume_state = train.load_json_or_default(args.state_path, {}) if not args.fresh else {}
    if bool(args.enable_rbf_correction):
        train.validate_resume_config(args, resume_state)

    source_payload, rbf_payload = load_start_rbf_config(args, start_config_path)
    rbf_payload = apply_rbf_json_defaults(
        rbf_payload,
        use_feature_normalization=args.rbf_use_feature_normalization,
    )
    current_weights = np.asarray(rbf_payload["weights"], dtype=np.float64)
    if not bool(args.enable_rbf_correction):
        run_shadow_collect_mode(
            args=args,
            start_config_path=start_config_path,
            current_weights=current_weights,
        )
        return

    direction_context = build_spsa_directions(
        args,
        source_payload,
        rbf_payload,
        current_weights,
    )
    parameter_names = direction_context["parameter_names"]
    weight_mask = direction_context["weight_mask"]
    spsa_direction_names = direction_context["direction_names"]
    spsa_direction_summary = direction_context["direction_summary"]
    spsa_direction_matrices = direction_context["direction_matrices"]
    contact_basis_selection = direction_context["contact_basis_selection"]
    optimized_dimension_count = direction_context["optimized_dimension_count"]

    if resume_state:
        state_basis_indices = resume_state.get("contact_top_basis_indices")
        current_basis_indices = (
            None
            if contact_basis_selection is None
            else list(contact_basis_selection.get("basis_indices", []))
        )
        if state_basis_indices is not None and state_basis_indices != current_basis_indices:
            raise RuntimeError(
                "Existing SPSA state used different contact top-K basis indices. "
                "Use --fresh or a different --spsa-dir to start a separate run. "
                f"State={state_basis_indices!r}, current={current_basis_indices!r}"
            )

    resume_best_objective = resume_state.get("best_objective", float("inf"))
    best_objective = (
        float("inf") if resume_best_objective is None else float(resume_best_objective)
    )
    best_config_path = args.best_config_path if args.best_config_path.exists() and not args.fresh else None
    start_iteration = int(resume_state.get("iteration", 0)) + 1 if resume_state else 1

    print("auto_run mode: one process, one RLEnv_Rbf_Comp2 residual instance")
    print(f"base_config={format_config_source(start_config_path)}")
    print(f"spsa_dir={args.spsa_dir}")
    print(f"summary_log={args.summary_log_path}")
    print(f"enable_rbf_correction={args.enable_rbf_correction}")
    print(f"rbf_use_feature_normalization={args.rbf_use_feature_normalization}")
    print(f"wrench_limit_objective_penalty={args.wrench_limit_objective_penalty}")
    print(f"current_baseline_evals={args.current_baseline_evals}")
    print(f"current_baseline_accept_margin={args.current_baseline_accept_margin}")
    print(f"reset_node_check_max_attempts={args.reset_node_check_max_attempts}")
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

    if start_iteration > int(args.max_iterations):
        print(
            f"SPSA already reached max_iterations: "
            f"{start_iteration - 1}/{args.max_iterations}"
        )
        return

    env = None
    policy = None
    if not args.dry_run:
        rollout = load_rollout_demo()
        env_config, loaded_rbf_config_path = build_runtime_env_config(
            args,
            start_config_path,
        )
        env = rollout.RLEnv_Rbf_Comp(rollout.get_data_path, config=env_config)
        policy = rollout.build_policy_from_env(env, rollout.ACTOR_PATH)
        print(f"runtime_rbf_config={loaded_rbf_config_path}")
        print(f"actor_path={rollout.ACTOR_PATH}")

    try:
        for iteration in range(start_iteration, int(args.max_iterations) + 1):
            rng = np.random.default_rng(int(args.random_seed) + int(iteration))
            ak = float(args.learning_rate) / (
                float(iteration) + float(args.stability_constant)
            ) ** float(args.alpha)
            ck = float(args.perturbation_scale) / float(iteration) ** float(args.gamma)

            perturbation, coefficient_delta = train.sample_spsa_perturbation(
                rng=rng,
                weights=current_weights,
                weight_mask=weight_mask,
                spsa_mode=args.spsa_mode,
                direction_matrices=spsa_direction_matrices,
            )
            plus_weights = current_weights + ck * perturbation
            minus_weights = current_weights - ck * perturbation

            iter_dir = args.spsa_dir / f"iter_{iteration:04d}"
            current_dir = iter_dir / "current"
            plus_dir = iter_dir / "plus"
            minus_dir = iter_dir / "minus"
            current_config_path = current_dir / CONFIG_FILENAME
            plus_config_path = plus_dir / CONFIG_FILENAME
            minus_config_path = minus_dir / CONFIG_FILENAME

            make_candidate_payload(
                args=args,
                source_payload=source_payload,
                rbf_payload=rbf_payload,
                weights=current_weights,
                output_path=current_config_path,
                iteration=iteration,
                candidate_name="current",
                ck=ck,
            )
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

            reset_poses = train.sample_iteration_reset_poses(
                args=args,
                iteration=iteration,
            )
            train.atomic_write_json(
                iter_dir / "paired_reset_poses.json",
                {
                    "iteration": int(iteration),
                    "pairing": "plus/minus share the same reset pose for each eval_idx",
                    "reset_poses": reset_poses,
                },
            )
            print(
                f"iter {iteration}: paired_reset_poses="
                f"{[item['target_eef_pose_w'][:3] for item in reset_poses]}"
            )

            baseline_eval_count = max(
                1,
                min(int(args.current_baseline_evals), int(args.evals_per_candidate)),
            )
            current_eval = evaluate_candidate_repeated_in_process(
                args=args,
                env=env,
                policy=policy,
                candidate_dir=current_dir,
                label=f"iter{iteration:04d}_current",
                reset_poses=reset_poses,
                weights=current_weights,
                eval_count=baseline_eval_count,
            )
            plus_eval = evaluate_candidate_repeated_in_process(
                args=args,
                env=env,
                policy=policy,
                candidate_dir=plus_dir,
                label=f"iter{iteration:04d}_plus",
                reset_poses=reset_poses,
                weights=plus_weights,
            )
            minus_eval = evaluate_candidate_repeated_in_process(
                args=args,
                env=env,
                policy=policy,
                candidate_dir=minus_dir,
                label=f"iter{iteration:04d}_minus",
                reset_poses=reset_poses,
                weights=minus_weights,
            )

            objective_plus = float(plus_eval["objective_score"])
            objective_minus = float(minus_eval["objective_score"])
            objective_current = float(current_eval["objective_score"])
            objective_plus_baseline = mean_objective_for_first_evals(
                plus_eval,
                baseline_eval_count,
            )
            objective_minus_baseline = mean_objective_for_first_evals(
                minus_eval,
                baseline_eval_count,
            )
            gradient_estimate = train.estimate_weight_gradient(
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
            proposed_update = np.clip(raw_update, -max_abs_update, max_abs_update)
            proposed_update = np.where(weight_mask, proposed_update, 0.0)
            accepted_direction = "plus" if objective_plus <= objective_minus else "minus"
            candidate_objective = min(objective_plus, objective_minus)
            candidate_config_path = (
                plus_config_path if accepted_direction == "plus" else minus_config_path
            )
            candidate_baseline_objective = min(
                objective_plus_baseline,
                objective_minus_baseline,
            )
            update_accepted = bool(
                candidate_baseline_objective
                < objective_current - float(args.current_baseline_accept_margin)
            )
            update_skip_reason = ""
            if update_accepted:
                applied_update = proposed_update
                current_weights = current_weights + applied_update
            else:
                applied_update = np.zeros_like(proposed_update)
                update_skip_reason = (
                    "candidate_not_better_than_current_baseline"
                    f"(candidate_baseline={candidate_baseline_objective:.6f}, "
                    f"current={objective_current:.6f}, "
                    f"margin={float(args.current_baseline_accept_margin):.6f})"
                )

            train.write_rbf_config(
                path=args.latest_config_path,
                source_payload=source_payload,
                rbf_payload=rbf_payload,
                weights=current_weights,
                metadata_updates={
                    "generated_by": "demo/demo_auto_run_rbf_onpolicy_spsa2.py",
                    "generated_at": train.now_string(),
                    "spsa_iteration": int(iteration),
                    "spsa_candidate": "latest_update",
                    "spsa_mode": args.spsa_mode,
                    "spsa_ak": ak,
                    "spsa_ck": ck,
                    "spsa_objective_current": objective_current,
                    "spsa_objective_plus": objective_plus,
                    "spsa_objective_minus": objective_minus,
                    "spsa_objective_plus_baseline": objective_plus_baseline,
                    "spsa_objective_minus_baseline": objective_minus_baseline,
                    "spsa_current_baseline_evals": int(baseline_eval_count),
                    "spsa_current_baseline_accept_margin": float(
                        args.current_baseline_accept_margin
                    ),
                    "spsa_update_accepted": bool(update_accepted),
                    "spsa_update_skip_reason": update_skip_reason,
                    "spsa_parameter_scope": args.parameter_scope,
                    "contact_output_mode": args.contact_output_mode,
                    "spsa_optimized_dimensions": int(optimized_dimension_count),
                    "spsa_direction_names": list(spsa_direction_names),
                    "spsa_direction_summary": list(spsa_direction_summary),
                    "contact_basis_selection": contact_basis_selection,
                    "paired_reset_poses": reset_poses,
                    "enable_rbf_correction": bool(args.enable_rbf_correction),
                    "source_base_config": format_config_source(args.base_config_path),
                },
            )
            train.copy_config(
                args.latest_config_path,
                iter_dir / "latest_update" / CONFIG_FILENAME,
            )

            if candidate_objective < best_objective:
                best_objective = candidate_objective
                best_config_path = args.best_config_path
                train.copy_config(candidate_config_path, args.best_config_path)

            train.atomic_write_json(
                args.state_path,
                {
                    "updated_at": train.now_string(),
                    "iteration": int(iteration),
                    "latest_config_path": str(args.latest_config_path),
                    "best_config_path": None if best_config_path is None else str(best_config_path),
                    "best_objective": None if not np.isfinite(best_objective) else float(best_objective),
                    "latest_update_accepted": bool(update_accepted),
                    "latest_update_skip_reason": update_skip_reason,
                    "last_objective_current": objective_current,
                    "last_objective_plus": objective_plus,
                    "last_objective_minus": objective_minus,
                    "last_objective_plus_baseline": objective_plus_baseline,
                    "last_objective_minus_baseline": objective_minus_baseline,
                    "current_baseline_evals": int(baseline_eval_count),
                    "current_baseline_accept_margin": float(
                        args.current_baseline_accept_margin
                    ),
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
                    "reset_node_check_retry_delay_sec": float(args.reset_node_check_retry_delay_sec),
                    "last_paired_reset_poses": reset_poses,
                    "base_config_path": format_config_source(args.base_config_path),
                    "start_config_path": format_config_source(start_config_path),
                    "runner": "in_process_auto_run",
                },
            )

            append_spsa2_summary(
                args.summary_log_path,
                {
                    "iteration": int(iteration),
                    "objective_current": train.format_objective(objective_current),
                    "objective_plus": train.format_objective(objective_plus),
                    "objective_minus": train.format_objective(objective_minus),
                    "objective_plus_baseline": train.format_objective(
                        objective_plus_baseline
                    ),
                    "objective_minus_baseline": train.format_objective(
                        objective_minus_baseline
                    ),
                    "success_rate_current": f"{float(current_eval['success_rate']):.3f}",
                    "success_rate_plus": f"{float(plus_eval['success_rate']):.3f}",
                    "success_rate_minus": f"{float(minus_eval['success_rate']):.3f}",
                    "baseline_eval_count": int(baseline_eval_count),
                    "baseline_accept_margin": f"{float(args.current_baseline_accept_margin):.6f}",
                    "update_accepted": int(bool(update_accepted)),
                    "update_skip_reason": update_skip_reason,
                    "failure_reasons_current": current_eval.get("failure_reasons", ""),
                    "failure_reasons_plus": plus_eval.get("failure_reasons", ""),
                    "failure_reasons_minus": minus_eval.get("failure_reasons", ""),
                    "enable_rbf_correction": int(bool(args.enable_rbf_correction)),
                    "spsa_mode": args.spsa_mode,
                    "optimized_dimensions": int(optimized_dimension_count),
                    "accepted_direction": accepted_direction,
                    "ak": f"{ak:.8f}",
                    "ck": f"{ck:.8f}",
                    "gradient_l2": f"{float(np.linalg.norm(gradient_estimate)):.8f}",
                    "proposed_update_l2": f"{float(np.linalg.norm(proposed_update)):.8f}",
                    "proposed_update_max_abs": f"{float(np.max(np.abs(proposed_update))):.8f}",
                    "update_l2": f"{float(np.linalg.norm(applied_update)):.8f}",
                    "update_max_abs": f"{float(np.max(np.abs(applied_update))):.8f}",
                    "best_objective": train.format_objective(best_objective),
                },
            )
            failure_parts = []
            if plus_eval.get("failure_reasons"):
                failure_parts.append(f"fail+={plus_eval['failure_reasons']}")
            if minus_eval.get("failure_reasons"):
                failure_parts.append(f"fail-={minus_eval['failure_reasons']}")
            failure_text = (
                " | " + " | ".join(failure_parts)
                if failure_parts
                else ""
            )
            print(
                f"iter {iteration}/{args.max_iterations} | "
                f"J0={train.format_objective(objective_current)} "
                f"J+={train.format_objective(objective_plus)} "
                f"J-={train.format_objective(objective_minus)} | "
                f"J+b={train.format_objective(objective_plus_baseline)} "
                f"J-b={train.format_objective(objective_minus_baseline)} | "
                f"accept={int(bool(update_accepted))} | "
                f"success+={float(plus_eval['success_rate']):.2f} "
                f"success-={float(minus_eval['success_rate']):.2f} | "
                f"best={train.format_objective(best_objective)} | "
                f"update_max={float(np.max(np.abs(applied_update))):.6f}"
                f"{failure_text}"
            )
            if update_skip_reason:
                print(f"iter {iteration}: skipped latest update: {update_skip_reason}")
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
