import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RBF_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_2_1"
# DEFAULT_RBF_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_2_1" / "auto_train" / "loop_0074"
DEFAULT_AUTO_DIR = DEFAULT_RBF_RESULT_DIR / "auto_train"
DEFAULT_RESET_SCRIPT = PROJECT_ROOT / "demo" / "demo_reset_pre_rl.py"
DEFAULT_SAMPLE_SCRIPT = PROJECT_ROOT / "demo" / "demo_rl_policy_run_rbf_comp.py"
DEFAULT_FINETUNE_SCRIPT = PROJECT_ROOT / "tools" / "finetune_rbf_weights_onpolicy.py"
DEFAULT_TEST_ONLY = False

DEFAULT_MAX_W_UPDATES = 30
DEFAULT_MAX_LOOPS = 500
DEFAULT_TARGET_OBJECTIVE_MEAN = 2.0
DEFAULT_MIN_NEW_RUNS_TO_UPDATE = 10
DEFAULT_MIN_NEW_CONTACT_ROWS_TO_UPDATE = 1200

DEFAULT_MIN_NEW_ROWS_TO_UPDATE = 5
DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS = 3
DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC = 5.0
DEFAULT_PRE_RESET_SLEEP_SEC = 5.0
RBF_RESULT_DIR_ENV_VAR = "RL_PLACE_RBF_RESULT_DIR"
MISSING_ROS_NODES_MARKER = "Required ROS 2 nodes were not detected"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run repeated real-robot RBF on-policy data collection and W updates. "
            "This scheduler calls the existing reset, policy rollout, and finetune scripts "
            "as child processes and writes a durable state/log trail under result/rbf_1."
        )
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--reset-script", type=Path, default=DEFAULT_RESET_SCRIPT)
    parser.add_argument("--sample-script", type=Path, default=DEFAULT_SAMPLE_SCRIPT)
    parser.add_argument("--finetune-script", type=Path, default=DEFAULT_FINETUNE_SCRIPT)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RBF_RESULT_DIR)
    parser.add_argument("--auto-dir", type=Path, default=DEFAULT_AUTO_DIR)
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=DEFAULT_RBF_RESULT_DIR / "rbf_input_samples.csv",
    )
    parser.add_argument(
        "--finetune-state-path",
        type=Path,
        default=DEFAULT_RBF_RESULT_DIR / "rbf_weight_onpolicy_state.json",
    )
    parser.add_argument(
        "--finetune-output-path",
        type=Path,
        default=DEFAULT_RBF_RESULT_DIR / "rbf_weight_onpolicy_next.json",
    )
    parser.add_argument(
        "--finetune-log-path",
        type=Path,
        default=DEFAULT_RBF_RESULT_DIR / "finetune_rbf_weights_onpolicy.log",
    )
    parser.add_argument(
        "--max-w-updates",
        type=int,
        default=DEFAULT_MAX_W_UPDATES,
        help="Stop after this many successful W updates in this auto-training run.",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=DEFAULT_MAX_LOOPS,
        help="Stop after this many outer reset/sample loops, even if W was not updated.",
    )
    parser.add_argument(
        "--target-objective-mean",
        type=float,
        default=DEFAULT_TARGET_OBJECTIVE_MEAN,
        help=(
            "Stop when the mean rollout objective from the latest finetune batch is at or "
            "below this value. This is intentionally conservative and can be retuned."
        ),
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
    parser.add_argument(
        "--require-apply-to-control",
        action="store_true",
        help="Mirror finetune's apply_to_control filter when checking whether enough data exists.",
    )
    parser.add_argument(
        "--sleep-between-steps-sec",
        type=float,
        default=1.0,
        help="Small pause between child scripts.",
    )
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
        "--reset-node-check-max-attempts",
        type=int,
        default=DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS,
        help=(
            "Retry reset this many times when ROS 2 nodes are not detected. "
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
        "--finetune-extra-args",
        nargs=argparse.REMAINDER,
        default=None,
        help="Extra arguments appended to the finetune command. Put this option last.",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        default=DEFAULT_TEST_ONLY,
        help=(
            "Only run reset and policy rollout loops for evaluation/data collection; "
            "never execute finetune or update W."
        ),
    )
    parser.add_argument(
        "--fresh-auto-state",
        action="store_true",
        help="Start a fresh scheduler state file. This does not delete CSV, W, or finetune state.",
    )
    parser.add_argument(
        "--keep-going-on-child-failure",
        action="store_true",
        help="Continue the outer loop after a child script exits non-zero.",
    )
    parser.add_argument(
        "--no-backup-csv",
        action="store_true",
        help="Do not copy the latest CSV into auto_train/latest after sampling.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print and record planned child commands; do not execute robot scripts.",
    )
    return parser.parse_args()


def resolve_auto_paths(args):
    args.result_dir = Path(args.result_dir)
    if args.auto_dir == DEFAULT_AUTO_DIR:
        args.auto_dir = args.result_dir / "auto_train"
    if args.csv_path == DEFAULT_RBF_RESULT_DIR / "rbf_input_samples.csv":
        args.csv_path = args.result_dir / "rbf_input_samples.csv"
    if args.finetune_state_path == DEFAULT_RBF_RESULT_DIR / "rbf_weight_onpolicy_state.json":
        args.finetune_state_path = args.result_dir / "rbf_weight_onpolicy_state.json"
    if args.finetune_output_path == DEFAULT_RBF_RESULT_DIR / "rbf_weight_onpolicy_next.json":
        args.finetune_output_path = args.result_dir / "rbf_weight_onpolicy_next.json"
    if args.finetune_log_path == DEFAULT_RBF_RESULT_DIR / "finetune_rbf_weights_onpolicy.log":
        args.finetune_log_path = args.result_dir / "finetune_rbf_weights_onpolicy.log"
    args.finetune_initial_config_path = args.result_dir / "rbf_weight_init_supervised.json"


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


def now_string() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def init_or_load_auto_state(args) -> dict:
    state_path = args.auto_dir / "auto_train_state.json"
    if state_path.exists() and not args.fresh_auto_state:
        state = load_json_or_default(state_path, {})
        state.setdefault("resumed_at", []).append(now_string())
        state.setdefault("loops", [])
        state.setdefault("w_updates_done", 0)
        state.setdefault("last_objective_mean", None)
        state.setdefault("config", {})["test_only"] = bool(args.test_only)
        state["status"] = "running"
        state["stop_reason"] = None
        return state

    return {
        "started_at": now_string(),
        "updated_at": now_string(),
        "status": "running",
        "w_updates_done": 0,
        "last_objective_mean": None,
        "stop_reason": None,
        "config": {
            "max_w_updates": int(args.max_w_updates),
            "max_loops": int(args.max_loops),
            "target_objective_mean": float(args.target_objective_mean),
            "min_new_rows_to_update": int(args.min_new_rows_to_update),
            "min_new_contact_rows_to_update": int(args.min_new_contact_rows_to_update),
            "min_new_runs_to_update": int(args.min_new_runs_to_update),
            "require_apply_to_control": bool(args.require_apply_to_control),
            "test_only": bool(args.test_only),
            "reset_node_check_max_attempts": int(args.reset_node_check_max_attempts),
            "reset_node_check_retry_delay_sec": float(args.reset_node_check_retry_delay_sec),
            "csv_path": str(args.csv_path),
            "finetune_state_path": str(args.finetune_state_path),
            "finetune_output_path": str(args.finetune_output_path),
        },
        "loops": [],
    }


def save_auto_state(args, state: dict) -> None:
    state["updated_at"] = now_string()
    atomic_write_json(args.auto_dir / "auto_train_state.json", state)


def format_command(command: list) -> str:
    return " ".join(str(item) for item in command)


def format_duration(seconds) -> str:
    if seconds is None:
        return "unknown"
    seconds = float(seconds)
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    remain = seconds - 60 * minutes
    return f"{minutes}m{remain:.0f}s"


def run_child_process(
    *,
    label: str,
    command: list,
    input_text: str,
    log_path: Path,
    cwd: Path,
    dry_run: bool,
    env: dict | None = None,
) -> dict:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = now_string()
    start_time = time.time()
    result = {
        "label": label,
        "command": [str(item) for item in command],
        "log_path": str(log_path),
        "started_at": started_at,
        "finished_at": None,
        "duration_sec": None,
        "returncode": None,
        "status": "dry_run" if dry_run else "running",
    }

    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write("=" * 80 + "\n")
        log_file.write(f"started_at: {started_at}\n")
        log_file.write(f"label: {label}\n")
        log_file.write(f"cwd: {cwd}\n")
        log_file.write(f"command: {format_command(command)}\n")
        log_file.write("-" * 80 + "\n")
        log_file.flush()

        if dry_run:
            log_file.write("[dry-run] child process was not executed.\n")
            result["returncode"] = 0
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
            result["returncode"] = int(process.wait())

        finished_at = now_string()
        result["finished_at"] = finished_at
        result["duration_sec"] = float(time.time() - start_time)
        result["status"] = "ok" if result["returncode"] == 0 else "failed"
        log_file.write("-" * 80 + "\n")
        log_file.write(f"finished_at: {finished_at}\n")
        log_file.write(f"returncode: {result['returncode']}\n")
        log_file.write(f"duration_sec: {result['duration_sec']:.3f}\n")
        log_file.flush()

    return result


def child_log_contains(result: dict, marker: str) -> bool:
    log_path = result.get("log_path")
    if not log_path:
        return False
    try:
        return marker in Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def reset_failed_because_ros_nodes_missing(result: dict) -> bool:
    return (
        int(result.get("returncode", 0)) != 0
        and child_log_contains(result, MISSING_ROS_NODES_MARKER)
    )


def read_processed_run_ids(state_path: Path) -> set[str]:
    state = load_json_or_default(state_path, {})
    return {str(run_id) for run_id in state.get("processed_run_ids", [])}


def row_bool(row: dict, key: str) -> bool:
    return str(row.get(key, "0")).strip().lower() not in {"", "0", "false", "none"}


def measure_new_data(args) -> dict:
    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        return {
            "csv_path": str(csv_path),
            "csv_exists": False,
            "num_new_runs": 0,
            "num_new_rows": 0,
            "num_new_contact_rows": 0,
            "candidate_run_ids": [],
            "meets_threshold": False,
        }

    processed_run_ids = read_processed_run_ids(args.finetune_state_path)
    run_rows = {}
    run_has_apply = {}
    with csv_path.open("r", encoding="utf-8", newline="") as file_obj:
        for row in csv.DictReader(file_obj):
            run_id = str(row.get("run_id", "")).strip()
            if not run_id or run_id in processed_run_ids:
                continue
            run_rows.setdefault(run_id, []).append(row)
            run_has_apply[run_id] = run_has_apply.get(run_id, False) or row_bool(
                row,
                "rbf_apply_to_control",
            )

    candidate_run_ids = [
        run_id
        for run_id in run_rows
        if (not args.require_apply_to_control or run_has_apply.get(run_id, False))
    ]
    candidate_rows = [
        row for run_id in candidate_run_ids for row in run_rows.get(run_id, [])
    ]
    num_new_contact_rows = sum(
        1 for row in candidate_rows if row_bool(row, "rbf_contact_active")
    )
    meets_threshold = (
        len(candidate_run_ids) >= int(args.min_new_runs_to_update)
        and len(candidate_rows) >= int(args.min_new_rows_to_update)
        and num_new_contact_rows >= int(args.min_new_contact_rows_to_update)
    )
    return {
        "csv_path": str(csv_path),
        "csv_exists": True,
        "num_new_runs": int(len(candidate_run_ids)),
        "num_new_rows": int(len(candidate_rows)),
        "num_new_contact_rows": int(num_new_contact_rows),
        "candidate_run_ids": candidate_run_ids,
        "meets_threshold": bool(meets_threshold),
    }


def compute_latest_objective_mean(output_path: Path, state_path: Path):
    payload = load_json_or_default(output_path, {})
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    run_summary = metadata.get("run_summary")
    if not isinstance(run_summary, dict):
        finetune_state = load_json_or_default(state_path, {})
        run_summary = finetune_state.get("last_run_summary", {})
    scores = [
        float(item["objective_score"])
        for item in run_summary.values()
        if isinstance(item, dict) and "objective_score" in item
    ]
    if not scores:
        return None
    return float(sum(scores) / len(scores))


def copy_if_exists(src: Path, dst: Path) -> bool:
    src = Path(src)
    if not src.exists():
        return False
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def backup_latest_outputs(args, *, loop_dir: Path, include_csv: bool) -> dict:
    latest_dir = args.auto_dir / "latest"
    backups = {}
    if include_csv and not args.no_backup_csv:
        backups["csv_latest"] = copy_if_exists(
            args.csv_path,
            latest_dir / args.csv_path.name,
        )
    backups["finetune_output_latest"] = copy_if_exists(
        args.finetune_output_path,
        latest_dir / args.finetune_output_path.name,
    )
    backups["finetune_state_latest"] = copy_if_exists(
        args.finetune_state_path,
        latest_dir / args.finetune_state_path.name,
    )
    backups["finetune_log_latest"] = copy_if_exists(
        args.finetune_log_path,
        latest_dir / args.finetune_log_path.name,
    )
    backups["finetune_output_loop"] = copy_if_exists(
        args.finetune_output_path,
        loop_dir / args.finetune_output_path.name,
    )
    backups["finetune_state_loop"] = copy_if_exists(
        args.finetune_state_path,
        loop_dir / args.finetune_state_path.name,
    )
    return backups


def build_finetune_command(args) -> list:
    command = [
        args.python,
        "-u",
        args.finetune_script,
        "--csv-path",
        args.csv_path,
        "--output-path",
        args.finetune_output_path,
        "--state-path",
        args.finetune_state_path,
        "--state-output-path",
        str(args.finetune_state_path),
        "--log-path",
        args.finetune_log_path,
        "--min-new-rows-to-update",
        str(args.min_new_rows_to_update),
        "--min-new-contact-rows-to-update",
        str(args.min_new_contact_rows_to_update),
        "--min-new-runs-to-update",
        str(args.min_new_runs_to_update),
    ]
    if not Path(args.finetune_output_path).exists():
        command.extend(["--rbf-config-path", args.finetune_initial_config_path])
    if args.require_apply_to_control:
        command.append("--require-apply-to-control")
    if args.finetune_extra_args:
        command.extend(args.finetune_extra_args)
    return command


def should_stop(args, state: dict) -> tuple[bool, str | None]:
    if (
        not args.test_only
        and int(state.get("w_updates_done", 0)) >= int(args.max_w_updates)
    ):
        return True, f"max_w_updates reached: {state.get('w_updates_done')}"
    if len(state.get("loops", [])) >= int(args.max_loops):
        return True, f"max_loops reached: {len(state.get('loops', []))}"
    objective_mean = state.get("last_objective_mean")
    if (
        not args.test_only
        and objective_mean is not None
        and float(objective_mean) <= float(args.target_objective_mean)
    ):
        return True, (
            "target_objective_mean reached: "
            f"{float(objective_mean):.6f} <= {float(args.target_objective_mean):.6f}"
        )
    return False, None


def main():
    args = parse_args()
    resolve_auto_paths(args)
    args.auto_dir.mkdir(parents=True, exist_ok=True)
    state = init_or_load_auto_state(args)
    save_auto_state(args, state)

    child_env = os.environ.copy()
    child_env[RBF_RESULT_DIR_ENV_VAR] = str(args.result_dir)

    print("自动 on-policy RBF 训练调度启动")
    print(f"result_dir = {args.result_dir}")
    print(f"sample env {RBF_RESULT_DIR_ENV_VAR} = {child_env[RBF_RESULT_DIR_ENV_VAR]}")
    print(f"auto_state = {args.auto_dir / 'auto_train_state.json'}")
    print(f"csv_path = {args.csv_path}")
    print(f"finetune_initial_config = {args.finetune_initial_config_path}")
    print(f"finetune_output = {args.finetune_output_path}")
    print(f"max_w_updates = {args.max_w_updates}")
    print(f"max_loops = {args.max_loops}")
    print(f"target_objective_mean = {args.target_objective_mean}")
    print(f"test_only = {args.test_only}")
    print("reset 输入默认是 y + 3，也就是随机化 pre-RL 模式。")
    if args.test_only:
        print("test-only 模式：只执行 reset 和 rollout，不运行 finetune，不更新 W。")

    try:
        while True:
            stop, reason = should_stop(args, state)
            if stop:
                state["status"] = "stopped"
                state["stop_reason"] = reason
                save_auto_state(args, state)
                print(f"停止：{reason}")
                break

            loop_idx = len(state.get("loops", [])) + 1
            loop_dir = args.auto_dir / f"loop_{loop_idx:04d}"
            loop_dir.mkdir(parents=True, exist_ok=True)
            loop_record = {
                "loop_idx": loop_idx,
                "started_at": now_string(),
                "loop_dir": str(loop_dir),
                "steps": [],
                "new_data_before_finetune": None,
                "test_only": bool(args.test_only),
                "finetune_executed": False,
                "objective_mean_after_finetune": None,
                "finished_at": None,
                "status": "running",
            }
            state.setdefault("loops", []).append(loop_record)
            save_auto_state(args, state)

            print(
                f"\n[loop {loop_idx}] start | "
                f"W updates {state.get('w_updates_done', 0)}/{args.max_w_updates} | "
                f"last objective mean={state.get('last_objective_mean')}"
            )
            reset_result = None
            max_reset_attempts = max(1, int(args.reset_node_check_max_attempts))
            for reset_attempt_idx in range(1, max_reset_attempts + 1):
                log_name = "01_reset_pre_rl.log"
                if reset_attempt_idx > 1:
                    log_name = f"01_reset_pre_rl_attempt_{reset_attempt_idx}.log"
                print(
                    f"[loop {loop_idx}] reset: running randomized pre-RL mode 3 "
                    f"(attempt {reset_attempt_idx}/{max_reset_attempts})"
                )
                time.sleep(DEFAULT_PRE_RESET_SLEEP_SEC)
                reset_result = run_child_process(
                    label=f"loop{loop_idx:04d}_reset_attempt{reset_attempt_idx}",
                    command=[args.python, "-u", args.reset_script],
                    input_text=args.reset_input,
                    log_path=loop_dir / log_name,
                    cwd=PROJECT_ROOT,
                    dry_run=args.dry_run,
                    env=child_env,
                )
                reset_result["attempt_idx"] = reset_attempt_idx
                reset_result["max_attempts"] = max_reset_attempts
                loop_record["steps"].append(reset_result)
                save_auto_state(args, state)
                print(
                    f"[loop {loop_idx}] reset: {reset_result['status']} "
                    f"rc={reset_result['returncode']} "
                    f"dt={format_duration(reset_result['duration_sec'])} | "
                    f"log={reset_result['log_path']}"
                )
                if reset_result["returncode"] == 0:
                    break
                if not reset_failed_because_ros_nodes_missing(reset_result):
                    break
                if reset_attempt_idx >= max_reset_attempts:
                    break
                delay_sec = max(float(args.reset_node_check_retry_delay_sec), 0.0)
                print(
                    f"[loop {loop_idx}] reset: ROS nodes not detected; "
                    f"retrying in {delay_sec:.1f}s"
                )
                time.sleep(delay_sec)

            if reset_result is None:
                raise RuntimeError("Internal error: reset was not attempted.")
            if reset_result["returncode"] != 0 and not args.keep_going_on_child_failure:
                loop_record["status"] = "failed"
                state["status"] = "failed"
                if reset_failed_because_ros_nodes_missing(reset_result):
                    state["stop_reason"] = (
                        "reset script failed: ROS 2 nodes were not detected after "
                        f"{max_reset_attempts} attempts"
                    )
                else:
                    state["stop_reason"] = "reset script failed"
                save_auto_state(args, state)
                break
            time.sleep(max(float(args.sleep_between_steps_sec), 0.0))

            print(f"[loop {loop_idx}] sample: running policy rollout")
            sample_result = run_child_process(
                label=f"loop{loop_idx:04d}_sample",
                command=[args.python, "-u", args.sample_script],
                input_text=args.sample_input,
                log_path=loop_dir / "02_policy_sample.log",
                cwd=PROJECT_ROOT,
                dry_run=args.dry_run,
                env=child_env,
            )
            loop_record["steps"].append(sample_result)
            loop_record["backups_after_sample"] = backup_latest_outputs(
                args,
                loop_dir=loop_dir,
                include_csv=True,
            )
            save_auto_state(args, state)
            print(
                f"[loop {loop_idx}] sample: {sample_result['status']} "
                f"rc={sample_result['returncode']} "
                f"dt={format_duration(sample_result['duration_sec'])} | "
                f"log={sample_result['log_path']}"
            )
            if sample_result["returncode"] != 0 and not args.keep_going_on_child_failure:
                loop_record["status"] = "failed"
                state["status"] = "failed"
                state["stop_reason"] = "sample script failed"
                save_auto_state(args, state)
                break
            time.sleep(max(float(args.sleep_between_steps_sec), 0.0))

            data_summary = measure_new_data(args)
            loop_record["new_data_before_finetune"] = data_summary
            save_auto_state(args, state)
            print(
                f"[loop {loop_idx}] finetune check: "
                f"runs={data_summary['num_new_runs']}, "
                f"rows={data_summary['num_new_rows']}, "
                f"contact_rows={data_summary['num_new_contact_rows']}, "
                f"meets_threshold={data_summary['meets_threshold']}"
            )

            if args.test_only:
                loop_record["finetune_skip_reason"] = "test-only mode"
                print(f"[loop {loop_idx}] finetune: skipped, test-only mode")
            elif data_summary["meets_threshold"]:
                print(f"[loop {loop_idx}] finetune: updating W")
                finetune_result = run_child_process(
                    label=f"loop{loop_idx:04d}_finetune",
                    command=build_finetune_command(args),
                    input_text="",
                    log_path=loop_dir / "03_finetune_rbf_weights_onpolicy.log",
                    cwd=PROJECT_ROOT,
                    dry_run=args.dry_run,
                    env=child_env,
                )
                loop_record["steps"].append(finetune_result)
                loop_record["finetune_executed"] = True
                print(
                    f"[loop {loop_idx}] finetune: {finetune_result['status']} "
                    f"rc={finetune_result['returncode']} "
                    f"dt={format_duration(finetune_result['duration_sec'])} | "
                    f"log={finetune_result['log_path']}"
                )
                if finetune_result["returncode"] == 0:
                    state["w_updates_done"] = int(state.get("w_updates_done", 0)) + 1
                    objective_mean = compute_latest_objective_mean(
                        args.finetune_output_path,
                        args.finetune_state_path,
                    )
                    state["last_objective_mean"] = objective_mean
                    loop_record["objective_mean_after_finetune"] = objective_mean
                    loop_record["backups_after_finetune"] = backup_latest_outputs(
                        args,
                        loop_dir=loop_dir,
                        include_csv=False,
                    )
                    print(
                        f"[loop {loop_idx}] W update count: "
                        f"{state['w_updates_done']}/{args.max_w_updates} | "
                        f"objective_mean={objective_mean}"
                    )
                elif not args.keep_going_on_child_failure:
                    loop_record["status"] = "failed"
                    state["status"] = "failed"
                    state["stop_reason"] = "finetune script failed"
                    save_auto_state(args, state)
                    break
            else:
                loop_record["finetune_skip_reason"] = "new data below configured thresholds"
                print(f"[loop {loop_idx}] finetune: skipped, data below thresholds")

            loop_record["finished_at"] = now_string()
            loop_record["status"] = "ok"
            save_auto_state(args, state)
            print(
                f"[loop {loop_idx}] done | "
                f"W updates {state.get('w_updates_done', 0)}/{args.max_w_updates}"
            )

    except KeyboardInterrupt:
        state["status"] = "interrupted"
        state["stop_reason"] = "KeyboardInterrupt"
        save_auto_state(args, state)
        print("\n收到 KeyboardInterrupt，已保存 auto_train_state.json。")
        raise


if __name__ == "__main__":
    main()
