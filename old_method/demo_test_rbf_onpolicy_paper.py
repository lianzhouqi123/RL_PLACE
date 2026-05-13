import argparse
import contextlib
import csv
import queue
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np
import rclpy

import old_method.demo_auto_run_rbf_onpolicy_paper as paper_runner
import old_method.demo_auto_run_rbf_onpolicy_spsa2 as spsa2


PROJECT_ROOT = paper_runner.PROJECT_ROOT
CONFIG_FILENAME = paper_runner.CONFIG_FILENAME

# ===== 常用测试配置：一般只需要改这里 =====
ACTOR_PATH = PROJECT_ROOT / "result" / "128" / "actor_best.pth"
RBF_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_paper_1"
RBF_CONFIG_PATH = None  # None 表示自动搜索 paper on-policy 拟合得到的最新配置。
NUM_EVALS = 10
ENABLE_RBF_CORRECTION = True
# =========================================

DEFAULT_AUTO_DIR = RBF_RESULT_DIR / "auto_run_paper"  # paper on-policy 自动拟合脚本保存 latest/state/summary 的目录。
DEFAULT_TEST_DIR = RBF_RESULT_DIR / "test_runs_paper"  # 本测试脚本保存每次评估结果和汇总日志的目录。
DEFAULT_ENABLE_RBF_CSV_LOGGING = False  # 是否额外把测试 rollout 的逐步 RBF 输入/状态写入 CSV。
DEFAULT_RBF_USE_FEATURE_NORMALIZATION = True  # 是否使用配置中的 feature_scales 对 RBF 输入特征归一化。
DEFAULT_FAILURE_OBJECTIVE = paper_runner.DEFAULT_FAILURE_OBJECTIVE
DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY = (
    paper_runner.DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY
)
DEFAULT_RANDOM_SEED = 7007
DEFAULT_PRE_RESET_SLEEP_SEC = paper_runner.DEFAULT_PRE_RESET_SLEEP_SEC
DEFAULT_SLEEP_BETWEEN_STEPS_SEC = paper_runner.DEFAULT_SLEEP_BETWEEN_STEPS_SEC
DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS = (
    paper_runner.DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS
)
DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC = (
    paper_runner.DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Test a paper-version on-policy RL policy with optional RBFNN "
            "direct residual compensation. Space stops the current rollout "
            "and asks for manual success/failure."
        )
    )
    parser.add_argument("--actor-path", type=Path, default=ACTOR_PATH)
    parser.add_argument("--result-dir", type=Path, default=RBF_RESULT_DIR)
    parser.add_argument("--auto-dir", type=Path, default=DEFAULT_AUTO_DIR)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument(
        "--config-path",
        type=Path,
        default=RBF_CONFIG_PATH,
        help=(
            "Explicit paper RBF config to test. If omitted, search "
            "result-dir/rbf_weight_onpolicy_next.json, auto latest, "
            "supervised init, then cluster config."
        ),
    )
    parser.add_argument("--num-evals", type=int, default=NUM_EVALS)
    parser.add_argument(
        "--max-loops",
        type=int,
        default=None,
        help="Compatibility alias for --num-evals.",
    )
    parser.add_argument(
        "--enable-rbf-correction",
        action=argparse.BooleanOptionalAction,
        default=ENABLE_RBF_CORRECTION,
        help=(
            "Apply RBFNN delta K / delta D to the RL nominal admittance "
            "parameters during testing."
        ),
    )
    parser.add_argument(
        "--enable-rbf-csv-logging",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_RBF_CSV_LOGGING,
        help="Write per-step RBF CSV logs during testing.",
    )
    parser.add_argument(
        "--rbf-use-feature-normalization",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_RBF_USE_FEATURE_NORMALIZATION,
    )
    parser.add_argument("--failure-objective", type=float, default=DEFAULT_FAILURE_OBJECTIVE)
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
        "--dry-run",
        action="store_true",
        help="Exercise the control flow without moving the robot.",
    )
    args = parser.parse_args()
    if args.max_loops is not None:
        args.num_evals = int(args.max_loops)
    args.num_evals = max(1, int(args.num_evals))
    return args


def resolve_paths(args) -> None:
    args.result_dir = Path(args.result_dir)
    if Path(args.auto_dir) == DEFAULT_AUTO_DIR:
        args.auto_dir = args.result_dir / "auto_run_paper"
    else:
        args.auto_dir = Path(args.auto_dir)
    if Path(args.test_dir) == DEFAULT_TEST_DIR:
        args.test_dir = args.result_dir / "test_runs_paper"
    else:
        args.test_dir = Path(args.test_dir)
    args.summary_log_path = args.test_dir / "test_summary.csv"
    args.latest_config_path = args.auto_dir / "latest" / CONFIG_FILENAME
    args.parameter_scope = paper_runner.DEFAULT_PARAMETER_SCOPE


def make_runner_compatible_args(args):
    args.evals_per_candidate = int(args.num_evals)
    args.max_loops = int(args.num_evals)
    args.reset_node_check_max_attempts = max(
        1,
        int(args.reset_node_check_max_attempts),
    )
    args.reset_node_check_retry_delay_sec = max(
        float(args.reset_node_check_retry_delay_sec),
        0.0,
    )
    args.pre_reset_sleep_sec = max(float(args.pre_reset_sleep_sec), 0.0)
    args.sleep_between_steps_sec = max(float(args.sleep_between_steps_sec), 0.0)
    args.failure_objective = float(args.failure_objective)
    args.enable_rbf_csv_logging = bool(args.enable_rbf_csv_logging)
    args.wrench_limit_objective_penalty = max(
        float(args.wrench_limit_objective_penalty),
        0.0,
    )
    args.parameter_scope = paper_runner.DEFAULT_PARAMETER_SCOPE
    return args


def resolve_test_config_path(args) -> Path | None:
    if args.config_path is not None:
        config_path = Path(args.config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Explicit config not found: {config_path}")
        return config_path

    candidates = [
        Path(args.result_dir) / CONFIG_FILENAME,
        Path(args.latest_config_path),
        Path(args.result_dir) / "rbf_weight_init_supervised.json",
        Path(args.result_dir) / "rbf_cluster_config.json",
    ]
    for candidate_path in candidates:
        if candidate_path.exists():
            return candidate_path
    return None


def append_test_summary(log_path: Path, row: dict) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_id",
        "started_at",
        "config_path",
        "actor_path",
        "enable_rbf_correction",
        "enable_rbf_csv_logging",
        "num_evals",
        "objective_mean",
        "success_rate",
        "failure_reasons",
        "csv_path",
        "details_path",
    ]
    write_header = not log_path.exists() or log_path.stat().st_size <= 0
    with log_path.open("a", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fieldnames})


@contextlib.contextmanager
def raw_terminal_for_space_stop():
    if not sys.stdin.isatty():
        yield False
        return

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield True
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def space_pressed() -> bool:
    if not sys.stdin.isatty():
        return False
    readable, _, _ = select.select([sys.stdin], [], [], 0.0)
    if not readable:
        return False
    return sys.stdin.read(1) == " "


def ask_manual_success(default_success: bool) -> bool:
    prompt = (
        "\n本轮已手动停止。请输入 s 判定为成功；"
        "其他输入判定为失败，然后回车继续下一轮: "
    )
    try:
        answer = input(prompt).strip().lower()
    except EOFError:
        return bool(default_success)
    return answer == "s"


def build_step_row(*, rollout, run_id: str, step_idx: int, step_info: dict, done: bool) -> dict:
    row = {
        "run_id": str(run_id),
        "step_idx": int(step_idx),
        "done": int(bool(done)),
        "rbf_enabled": int(bool(step_info.get("rbf_enabled", False))),
        "rbf_apply_to_control": int(bool(step_info.get("rbf_apply_to_control", False))),
        "rbf_contact_active": int(bool(step_info.get("rbf_contact_active", False))),
        "rbf_contact_enter_condition_met": int(
            bool(step_info.get("rbf_contact_enter_condition_met", False))
        ),
        "rbf_contact_exit_condition_met": int(
            bool(step_info.get("rbf_contact_exit_condition_met", False))
        ),
        "rbf_contact_enter_counter": int(step_info.get("rbf_contact_enter_counter", 0)),
        "rbf_contact_exit_counter": int(step_info.get("rbf_contact_exit_counter", 0)),
        "rbf_contact_hold_timer_sec": float(
            step_info.get("rbf_contact_hold_timer_sec", 0.0)
        ),
        "rbf_feature_mode": str(step_info.get("rbf_feature_mode", "")),
        "wrench_world_norm": float(step_info.get("wrench_world_norm", 0.0)),
        "velocity_error_norm": float(step_info.get("velocity_error_norm", 0.0)),
        "actual_twist_norm": float(step_info.get("actual_twist_norm", 0.0)),
    }
    for prefix, size in rollout.RBFInputCsvLogger.VECTOR_SPECS:
        if prefix == "rbf_contact_norms":
            values = np.asarray(
                [
                    step_info.get("rbf_force_norm_local", 0.0),
                    step_info.get("rbf_torque_norm_local", 0.0),
                    step_info.get("rbf_feature_norm", 0.0),
                ],
                dtype=np.float64,
            )
        else:
            values = np.asarray(
                step_info.get(prefix, np.zeros(size)),
                dtype=np.float64,
            ).reshape(-1)
        if values.size != size:
            raise ValueError(
                f"`{prefix}` size mismatch: expected {size}, got {values.size}."
            )
        for idx, value in enumerate(values):
            row[f"{prefix}_{idx}"] = float(value)
    return row


def compute_objective_from_rows(rows: list[dict], run_id: str) -> float | None:
    if not rows:
        return None
    return spsa2.train.compute_objective_for_runs({run_id: rows}, [run_id])


def run_policy_rollout_for_test(
    *,
    args,
    env,
    policy,
    candidate_dir: Path,
    label: str,
    eval_idx: int,
) -> dict:
    rollout = spsa2.load_rollout_demo()
    total_steps = rollout.compute_total_steps(
        rollout.RUN_DURATION_SEC,
        rollout.POLICY_PERIOD_SEC,
    )
    rbf_csv_path = spsa2.resolve_candidate_csv_path(
        candidate_dir,
        apply_to_control=args.enable_rbf_correction,
    )
    run_id = (
        f"{time.strftime('%Y%m%d_%H%M%S')}_"
        f"{int(time.time_ns() % 1_000_000_000):09d}"
    )
    csv_logger = None
    if args.enable_rbf_csv_logging:
        csv_logger = rollout.RBFInputCsvLogger(
            rbf_csv_path,
            run_id=run_id,
            total_steps=total_steps,
        )

    result_queue = queue.Queue()
    stop_event = threading.Event()
    rbf_range_tracker = rollout.VectorRangeTracker()
    rows = []
    worker_error = None
    success = False
    stop_reason = ""
    step_count = 0
    manual_stop = False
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
        print(
            f"[sample {label} eval{eval_idx:02d}] rollout started; "
            "press Space to stop this eval manually."
        )
        with raw_terminal_for_space_stop() as terminal_enabled:
            if not terminal_enabled:
                print("[warn] stdin is not a TTY; Space manual stop is disabled.")
            while worker.is_alive() or not result_queue.empty():
                if space_pressed():
                    manual_stop = True
                    stop_reason = "manual_space_stop"
                    should_stop = True

                try:
                    message = result_queue.get(timeout=rollout.ASYNC_STATUS_POLL_SEC)
                except queue.Empty:
                    if should_stop:
                        stop_event.set()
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
                    if csv_logger is not None:
                        row = csv_logger.log_step(
                            step_idx=step_idx,
                            step_info=step_info,
                            done=done,
                        )
                    else:
                        row = build_step_row(
                            rollout=rollout,
                            run_id=run_id,
                            step_idx=step_idx,
                            step_info=step_info,
                            done=done,
                        )
                    rows.append(row)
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
        if manual_stop:
            env.stop_servo(timeout_sec=2.0)
            success = ask_manual_success(success)
            stop_reason = f"{stop_reason};manual_success={int(bool(success))}"
        return {
            "returncode": 0,
            "run_id": run_id,
            "csv_path": str(rbf_csv_path) if args.enable_rbf_csv_logging else "",
            "rows": rows,
            "success": bool(success),
            "manual_stop": bool(manual_stop),
            "stop_reason": stop_reason,
            "step_count": int(step_count),
            "duration_sec": float(time.time() - start_time),
        }
    except Exception as exc:  # noqa: BLE001 - objective can still be computed from rows.
        return {
            "returncode": 1,
            "run_id": run_id,
            "csv_path": str(rbf_csv_path) if args.enable_rbf_csv_logging else "",
            "rows": rows,
            "success": bool(success),
            "manual_stop": bool(manual_stop),
            "stop_reason": stop_reason,
            "step_count": int(step_count),
            "duration_sec": float(time.time() - start_time),
            "error": repr(exc),
        }
    finally:
        stop_event.set()
        if csv_logger is not None:
            csv_logger.close()
        env.stop_servo(timeout_sec=2.0)


def evaluate_once_for_test(
    *,
    args,
    env,
    policy,
    candidate_dir: Path,
    label: str,
    eval_idx: int,
    reset_pose: dict,
    weights: np.ndarray,
) -> dict:
    if args.dry_run:
        return {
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

    spsa2.set_env_rbf_weights(
        env,
        weights,
        apply_to_control=args.enable_rbf_correction,
    )
    reset_result, reset_results = spsa2.run_pre_rl_reset_with_retry(
        args=args,
        env=env,
        label=label,
        eval_idx=eval_idx,
        reset_pose=reset_pose,
    )
    if int(reset_result["returncode"]) != 0:
        reason = spsa2.format_reset_failure(reset_result, reset_results)
        raise RuntimeError(
            "Reset failed after all retry attempts; aborting test. "
            f"label={label}, eval_idx={eval_idx}, reason={reason}"
        )

    time.sleep(max(float(args.sleep_between_steps_sec), 0.0))
    sample_result = run_policy_rollout_for_test(
        args=args,
        env=env,
        policy=policy,
        candidate_dir=candidate_dir,
        label=label,
        eval_idx=eval_idx,
    )
    objective_score = compute_objective_from_rows(
        sample_result.get("rows", []),
        str(sample_result.get("run_id", "")),
    )
    objective_source = "rollout_memory"
    if objective_score is None:
        objective_score = float(args.failure_objective)
        objective_source = "failure_objective_no_valid_rollout"
    elif spsa2.sample_hit_wrench_limit(sample_result):
        objective_score = float(objective_score) + float(
            args.wrench_limit_objective_penalty
        )
        objective_source = (
            "rollout_memory+wrench_limit_penalty"
            f"({float(args.wrench_limit_objective_penalty):.3f})"
        )

    stored_sample_result = dict(sample_result)
    stored_sample_result["num_memory_rows"] = len(stored_sample_result.get("rows", []))
    stored_sample_result.pop("rows", None)
    result = {
        "label": label,
        "eval_idx": int(eval_idx),
        "success": bool(sample_result and sample_result.get("success", False)),
        "objective_score": float(objective_score),
        "objective_source": objective_source,
        "new_run_ids": [str(sample_result.get("run_id", ""))],
        "reset_returncode": int(reset_result["returncode"]),
        "reset_attempts": reset_results,
        "reset_pose": reset_pose,
        "sample_returncode": None if sample_result is None else int(sample_result["returncode"]),
        "sample_result": stored_sample_result,
    }
    print(
        f"[sample {label} eval{eval_idx:02d}] "
        f"success={int(bool(result['success']))} | "
        f"reason={spsa2.describe_sample_stop_reason(result)} | "
        f"J={spsa2.train.format_objective(result['objective_score'])} | "
        f"source={result['objective_source']}"
    )
    return result


def evaluate_repeated_for_test(
    *,
    args,
    env,
    policy,
    candidate_dir: Path,
    label: str,
    reset_poses: list[dict],
    weights: np.ndarray,
) -> dict:
    results = []
    for eval_idx in range(1, int(args.num_evals) + 1):
        print(f"\n[eval {eval_idx}/{args.num_evals}] reset -> rollout")
        result = evaluate_once_for_test(
            args=args,
            env=env,
            policy=policy,
            candidate_dir=candidate_dir,
            label=label,
            eval_idx=eval_idx,
            reset_pose=reset_poses[eval_idx - 1],
            weights=weights,
        )
        results.append(result)

    objective_scores = [float(item["objective_score"]) for item in results]
    success_values = [float(item["success"]) for item in results]
    return {
        "label": label,
        "eval_count": int(args.num_evals),
        "objective_score": float(np.mean(objective_scores)),
        "success_rate": float(np.mean(success_values)),
        "failure_reasons": spsa2.summarize_failure_reasons({"evals": results}),
        "evals": results,
    }


def main():
    args = parse_args()
    resolve_paths(args)
    args = make_runner_compatible_args(args)
    args.test_dir.mkdir(parents=True, exist_ok=True)

    start_config_path = resolve_test_config_path(args)
    source_payload, rbf_payload = spsa2.load_start_rbf_config(args, start_config_path)
    rbf_payload = spsa2.apply_rbf_json_defaults(
        rbf_payload,
        use_feature_normalization=args.rbf_use_feature_normalization,
    )
    weights = np.asarray(rbf_payload["weights"], dtype=np.float64)

    run_id = time.strftime("paper_test_%Y%m%d_%H%M%S")
    test_run_dir = args.test_dir / run_id
    candidate_dir = test_run_dir / "candidate"
    candidate_dir.mkdir(parents=True, exist_ok=True)

    if start_config_path is not None:
        spsa2.train.copy_config(
            start_config_path,
            test_run_dir / Path(start_config_path).name,
        )
    spsa2.train.atomic_write_json(
        test_run_dir / "test_config.json",
        {
            "run_id": run_id,
            "started_at": spsa2.train.now_string(),
            "config_path": spsa2.format_config_source(start_config_path),
            "actor_path": str(args.actor_path),
            "result_dir": str(args.result_dir),
            "auto_dir": str(args.auto_dir),
            "num_evals": int(args.num_evals),
            "enable_rbf_correction": bool(args.enable_rbf_correction),
            "enable_rbf_csv_logging": bool(args.enable_rbf_csv_logging),
            "rbf_use_feature_normalization": bool(args.rbf_use_feature_normalization),
            "rbf_residual_mode": "direct_nominal_plus_rbf",
            "failure_objective": float(args.failure_objective),
            "wrench_limit_objective_penalty": float(
                args.wrench_limit_objective_penalty
            ),
            "random_seed": int(args.random_seed),
        },
    )

    reset_poses = spsa2.train.sample_iteration_reset_poses(args=args, iteration=1)
    spsa2.train.atomic_write_json(
        test_run_dir / "reset_poses.json",
        {"reset_poses": reset_poses},
    )

    print("paper RBFNN test mode: no training, no W update")
    print("RBF residual mode: K/D_applied = K/D_nominal_from_RL + delta_K/D_RBF")
    print(f"test_dir={test_run_dir}")
    print(f"config={spsa2.format_config_source(start_config_path)}")
    print(f"actor_path={args.actor_path}")
    print(f"num_evals={args.num_evals}")
    print(f"enable_rbf_correction={args.enable_rbf_correction}")
    print(f"enable_rbf_csv_logging={args.enable_rbf_csv_logging}")
    print(f"rbf_use_feature_normalization={args.rbf_use_feature_normalization}")
    print(f"reset_poses={[item['target_eef_pose_w'][:3] for item in reset_poses]}")
    print("每轮 rollout 中按空格可手动停止，然后输入 s/其他 来判定成功/失败。")

    env = None
    try:
        if args.dry_run:
            env = None
            policy = None
        else:
            if not rclpy.ok():
                rclpy.init()
            rollout = spsa2.load_rollout_demo()
            env_config, loaded_rbf_config_path = spsa2.build_runtime_env_config(
                args,
                start_config_path,
            )
            env = rollout.RLEnv_Rbf_Comp(rollout.get_data_path, config=env_config)
            policy = rollout.build_policy_from_env(env, args.actor_path)
            print(f"runtime_rbf_config={loaded_rbf_config_path}")

        eval_result = evaluate_repeated_for_test(
            args=args,
            env=env,
            policy=policy,
            candidate_dir=candidate_dir,
            label=run_id,
            reset_poses=reset_poses,
            weights=weights,
        )

        details_path = test_run_dir / "test_result.json"
        spsa2.train.atomic_write_json(details_path, eval_result)
        append_test_summary(
            args.summary_log_path,
            {
                "run_id": run_id,
                "started_at": spsa2.train.now_string(),
                "config_path": spsa2.format_config_source(start_config_path),
                "actor_path": str(args.actor_path),
                "enable_rbf_correction": int(bool(args.enable_rbf_correction)),
                "enable_rbf_csv_logging": int(bool(args.enable_rbf_csv_logging)),
                "num_evals": int(args.num_evals),
                "objective_mean": spsa2.train.format_objective(
                    eval_result["objective_score"]
                ),
                "success_rate": f"{float(eval_result['success_rate']):.3f}",
                "failure_reasons": eval_result.get("failure_reasons", ""),
                "csv_path": str(candidate_dir) if args.enable_rbf_csv_logging else "",
                "details_path": str(details_path),
            },
        )
        print(
            f"test done | J={spsa2.train.format_objective(eval_result['objective_score'])} | "
            f"success_rate={float(eval_result['success_rate']):.3f} | "
            f"failures={eval_result.get('failure_reasons', '')}"
        )
        print(f"details={details_path}")
        print(f"summary_csv={args.summary_log_path}")
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
