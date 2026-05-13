import argparse
import csv
import queue
import threading
import time
from pathlib import Path

import numpy as np
import rclpy

import old_method.demo_auto_run_rbf_onpolicy_spsa2 as spsa2


PROJECT_ROOT = spsa2.PROJECT_ROOT
CONFIG_FILENAME = spsa2.CONFIG_FILENAME

DEFAULT_RBF_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_spsa_res_1"
DEFAULT_SPSA_DIR = DEFAULT_RBF_RESULT_DIR / "auto_run_spsa"
DEFAULT_TEST_DIR = DEFAULT_RBF_RESULT_DIR / "test_runs2"
DEFAULT_NUM_EVALS = 10
DEFAULT_ENABLE_RBF_CORRECTION = True
DEFAULT_ENABLE_RBF_CSV_LOGGING = False
DEFAULT_RBF_USE_FEATURE_NORMALIZATION = True
DEFAULT_FAILURE_OBJECTIVE = spsa2.DEFAULT_FAILURE_OBJECTIVE
DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY = (
    spsa2.DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY
)
DEFAULT_RANDOM_SEED = 7007
DEFAULT_PRE_RESET_SLEEP_SEC = spsa2.DEFAULT_PRE_RESET_SLEEP_SEC
DEFAULT_SLEEP_BETWEEN_STEPS_SEC = spsa2.DEFAULT_SLEEP_BETWEEN_STEPS_SEC
DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS = (
    spsa2.DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS
)
DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC = (
    spsa2.DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Test an RBF comp2 on-policy config without SPSA training. "
            "This reuses the in-process reset/rollout/objective path from "
            "demo_auto_run_rbf_onpolicy_spsa2.py, but never updates W."
        )
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RBF_RESULT_DIR)
    parser.add_argument("--spsa-dir", type=Path, default=DEFAULT_SPSA_DIR)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument(
        "--config-path",
        type=Path,
        default=None,
        help=(
            "Explicit RBF config to test. If omitted, search best -> SPSA best "
            "-> next -> SPSA latest -> supervised -> cluster."
        ),
    )
    parser.add_argument("--num-evals", type=int, default=DEFAULT_NUM_EVALS)
    parser.add_argument(
        "--max-loops",
        type=int,
        default=None,
        help="Compatibility alias for --num-evals.",
    )
    parser.add_argument(
        "--enable-rbf-correction",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_RBF_CORRECTION,
        help="Apply the RBF residual to the admittance controller during testing.",
    )
    parser.add_argument(
        "--enable-rbf-csv-logging",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_RBF_CSV_LOGGING,
        help=(
            "Write per-step RBF CSV logs. Disabled by default; objective is "
            "computed from in-memory rows when CSV logging is off."
        ),
    )
    parser.add_argument(
        "--rbf-use-feature-normalization",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_RBF_USE_FEATURE_NORMALIZATION,
    )
    parser.add_argument(
        "--failure-objective",
        type=float,
        default=DEFAULT_FAILURE_OBJECTIVE,
    )
    parser.add_argument(
        "--wrench-limit-objective-penalty",
        type=float,
        default=DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY,
    )
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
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
    if Path(args.spsa_dir) == DEFAULT_SPSA_DIR:
        args.spsa_dir = args.result_dir / "auto_run_spsa"
    else:
        args.spsa_dir = Path(args.spsa_dir)
    if Path(args.test_dir) == DEFAULT_TEST_DIR:
        args.test_dir = args.result_dir / "test_runs2"
    else:
        args.test_dir = Path(args.test_dir)
    args.summary_log_path = args.test_dir / "test_summary.csv"


def resolve_test_config_path(args) -> Path | None:
    if args.config_path is not None:
        config_path = Path(args.config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Explicit config not found: {config_path}")
        return config_path

    candidates = [
        Path(args.result_dir) / "rbf_weight_onpolicy_best.json",
        Path(args.spsa_dir) / "best" / CONFIG_FILENAME,
        Path(args.result_dir) / CONFIG_FILENAME,
        Path(args.spsa_dir) / "latest" / CONFIG_FILENAME,
        Path(args.result_dir) / "rbf_weight_init_supervised2.json",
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


def make_spsa2_compatible_args(args):
    # The reused evaluation helpers expect the same attribute names as the SPSA2
    # runner. These values are read-only in this test script.
    args.evals_per_candidate = int(args.num_evals)
    args.parameter_scope = "full_12d"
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
    return args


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
        return {
            "returncode": 0,
            "run_id": run_id,
            "csv_path": str(rbf_csv_path) if args.enable_rbf_csv_logging else "",
            "rows": rows,
            "success": bool(success),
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
    results = [
        evaluate_once_for_test(
            args=args,
            env=env,
            policy=policy,
            candidate_dir=candidate_dir,
            label=label,
            eval_idx=eval_idx,
            reset_pose=reset_poses[eval_idx - 1],
            weights=weights,
        )
        for eval_idx in range(1, int(args.num_evals) + 1)
    ]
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
    args = make_spsa2_compatible_args(args)
    args.test_dir.mkdir(parents=True, exist_ok=True)

    start_config_path = resolve_test_config_path(args)
    source_payload, rbf_payload = spsa2.load_start_rbf_config(
        args,
        start_config_path,
    )
    weights = np.asarray(rbf_payload["weights"], dtype=np.float64)

    run_id = time.strftime("test_%Y%m%d_%H%M%S")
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
            "result_dir": str(args.result_dir),
            "spsa_dir": str(args.spsa_dir),
            "num_evals": int(args.num_evals),
            "enable_rbf_correction": bool(args.enable_rbf_correction),
            "enable_rbf_csv_logging": bool(args.enable_rbf_csv_logging),
            "rbf_use_feature_normalization": bool(args.rbf_use_feature_normalization),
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

    print("rbf comp2 test mode: no training, no W update")
    print(f"test_dir={test_run_dir}")
    print(f"config={spsa2.format_config_source(start_config_path)}")
    print(f"num_evals={args.num_evals}")
    print(f"enable_rbf_correction={args.enable_rbf_correction}")
    print(f"enable_rbf_csv_logging={args.enable_rbf_csv_logging}")
    print(f"rbf_use_feature_normalization={args.rbf_use_feature_normalization}")
    print(f"reset_poses={[item['target_eef_pose_w'][:3] for item in reset_poses]}")

    env = None
    try:
        if args.dry_run:
            env = None
            policy = None
        else:
            rollout = spsa2.load_rollout_demo()
            env_config, loaded_rbf_config_path = spsa2.build_runtime_env_config(
                args,
                start_config_path,
            )
            env = rollout.RLEnv_Rbf_Comp(rollout.get_data_path, config=env_config)
            policy = rollout.build_policy_from_env(env, rollout.ACTOR_PATH)
            print(f"runtime_rbf_config={loaded_rbf_config_path}")
            print(f"actor_path={rollout.ACTOR_PATH}")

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
        if args.enable_rbf_csv_logging:
            append_test_summary(
                args.summary_log_path,
                {
                    "run_id": run_id,
                    "started_at": spsa2.train.now_string(),
                    "config_path": spsa2.format_config_source(start_config_path),
                    "enable_rbf_correction": int(bool(args.enable_rbf_correction)),
                    "enable_rbf_csv_logging": int(bool(args.enable_rbf_csv_logging)),
                    "num_evals": int(args.num_evals),
                    "objective_mean": spsa2.train.format_objective(
                        eval_result["objective_score"]
                    ),
                    "success_rate": f"{float(eval_result['success_rate']):.3f}",
                    "failure_reasons": eval_result.get("failure_reasons", ""),
                    "csv_path": str(candidate_dir),
                    "details_path": str(details_path),
                },
            )
        print(
            f"test done | J={spsa2.train.format_objective(eval_result['objective_score'])} | "
            f"success_rate={float(eval_result['success_rate']):.3f} | "
            f"failures={eval_result.get('failure_reasons', '')}"
        )
        print(f"details={details_path}")
        if args.enable_rbf_csv_logging:
            print(f"summary_csv={args.summary_log_path}")
        else:
            print("summary_csv=disabled")
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
