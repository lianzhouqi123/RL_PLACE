import argparse
import csv
import os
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


DEFAULT_RBF_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_2_1" / "auto_train" / "loop_0074"
DEFAULT_TEST_DIR = DEFAULT_RBF_RESULT_DIR / "test_runs"
DEFAULT_RESET_SCRIPT = PROJECT_ROOT / "demo" / "demo_reset_pre_rl.py"
DEFAULT_SAMPLE_SCRIPT = PROJECT_ROOT / "demo" / "demo_rl_policy_run_rbf_comp.py"
DEFAULT_ENABLE_RBF_CORRECTION = True

DEFAULT_MAX_LOOPS = 10
DEFAULT_PRE_RESET_SLEEP_SEC = 5.0
DEFAULT_SLEEP_BETWEEN_STEPS_SEC = 1.0
RBF_RESULT_DIR_ENV_VAR = "RL_PLACE_RBF_RESULT_DIR"
RBF_APPLY_TO_CONTROL_ENV_VAR = "RL_PLACE_APPLY_RBF_TO_CONTROL"
SUCCESS_MARKER = "成功插入虎钳"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run repeated RBF policy tests without finetuning. "
            "The only automatic stop condition is max loops."
        )
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--reset-script", type=Path, default=DEFAULT_RESET_SCRIPT)
    parser.add_argument("--sample-script", type=Path, default=DEFAULT_SAMPLE_SCRIPT)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RBF_RESULT_DIR)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--max-loops", type=int, default=DEFAULT_MAX_LOOPS)
    parser.add_argument(
        "--enable-rbf-correction",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_RBF_CORRECTION,
        help="Enable RBF admittance correction during rollout.",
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
        "--dry-run",
        action="store_true",
        help="Record planned commands without executing robot scripts.",
    )
    return parser.parse_args()


def resolve_paths(args):
    args.result_dir = Path(args.result_dir)
    if args.test_dir == DEFAULT_TEST_DIR:
        args.test_dir = args.result_dir / "test_runs"
    args.csv_paths = [
        args.result_dir / "rbf_input_samples.csv",
        args.result_dir / "rbf_input_samples_shadow.csv",
    ]
    args.summary_log_path = args.test_dir / "test_summary.csv"


def now_string() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def format_objective(value) -> str:
    if value is None:
        return "nan"
    return f"{float(value):.6f}"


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


def append_summary(log_path: Path, *, loop_idx: int, success: bool, objective_score):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size <= 0
    with log_path.open("a", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(
            file_obj,
            fieldnames=["loop_idx", "success", "objective_score"],
        )
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "loop_idx": int(loop_idx),
                "success": int(bool(success)),
                "objective_score": format_objective(objective_score),
            }
        )


def main():
    args = parse_args()
    resolve_paths(args)
    args.test_dir.mkdir(parents=True, exist_ok=True)

    child_env = os.environ.copy()
    child_env[RBF_RESULT_DIR_ENV_VAR] = str(args.result_dir)
    child_env[RBF_APPLY_TO_CONTROL_ENV_VAR] = (
        "1" if args.enable_rbf_correction else "0"
    )

    for loop_idx in range(1, int(args.max_loops) + 1):
        loop_dir = args.test_dir / f"loop_{loop_idx:04d}"
        loop_dir.mkdir(parents=True, exist_ok=True)
        rows_before = read_rows_by_run(args.csv_paths)
        run_ids_before = set(rows_before)

        time.sleep(max(float(args.pre_reset_sleep_sec), 0.0))
        reset_result = run_child_process(
            label=f"test{loop_idx:04d}_reset",
            command=[args.python, "-u", args.reset_script],
            input_text=args.reset_input,
            log_path=loop_dir / "01_reset_pre_rl.log",
            cwd=PROJECT_ROOT,
            dry_run=args.dry_run,
            env=child_env,
        )
        time.sleep(max(float(args.sleep_between_steps_sec), 0.0))

        sample_result = None
        if int(reset_result["returncode"]) == 0:
            sample_result = run_child_process(
                label=f"test{loop_idx:04d}_sample",
                command=[args.python, "-u", args.sample_script],
                input_text=args.sample_input,
                log_path=loop_dir / "02_policy_sample.log",
                cwd=PROJECT_ROOT,
                dry_run=args.dry_run,
                env=child_env,
            )

        rows_after = read_rows_by_run(args.csv_paths)
        new_run_ids = sorted(set(rows_after) - run_ids_before)
        objective_score = compute_objective_for_runs(rows_after, new_run_ids)

        sample_ok = sample_result is not None and int(sample_result["returncode"]) == 0
        success = (
            sample_ok
            and bool(new_run_ids)
            and log_contains(Path(sample_result["log_path"]), SUCCESS_MARKER)
        )
        append_summary(
            args.summary_log_path,
            loop_idx=loop_idx,
            success=success,
            objective_score=objective_score,
        )
        print(
            f"test {loop_idx}/{args.max_loops} | "
            f"success={int(success)} | "
            f"objective={format_objective(objective_score)}"
        )


if __name__ == "__main__":
    main()
