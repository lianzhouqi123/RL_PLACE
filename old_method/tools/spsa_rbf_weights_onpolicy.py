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

from old_method.tools.finetune_rbf_weights_onpolicy import (  # noqa: E402
    compute_rollout_objective_metrics,
    config as FINETUNE_CONFIG,
)
from old_method.tools.rbf_weight_fitting_common import (  # noqa: E402
    build_output_payload,
    ensure_rbf_arrays,
)


DEFAULT_RBF_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_2_1"
DEFAULT_SPSA_DIR = DEFAULT_RBF_RESULT_DIR / "spsa_train"
DEFAULT_RESET_SCRIPT = PROJECT_ROOT / "demo" / "demo_reset_pre_rl.py"
DEFAULT_SAMPLE_SCRIPT = PROJECT_ROOT / "demo" / "demo_rl_policy_run_rbf_comp.py"

DEFAULT_MAX_ITERATIONS = 20
DEFAULT_EVALS_PER_CANDIDATE = 1
DEFAULT_PARAMETER_SCOPE = "core_6d"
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

RBF_RESULT_DIR_ENV_VAR = "RL_PLACE_RBF_RESULT_DIR"
SUCCESS_MARKER = "成功插入虎钳"
CONFIG_FILENAME = "rbf_weight_onpolicy_next.json"
CSV_FILENAMES = ("rbf_input_samples.csv", "rbf_input_samples_shadow.csv")
STIFFNESS_PARAMETER_NAMES = {"kx", "ky", "kz", "krx", "kry", "krz"}
DAMPING_PARAMETER_NAMES = {"dx", "dy", "dz", "drx", "dry", "drz"}
CORE_PARAMETER_NAMES = {"kx", "ky", "krz", "dx", "dy", "drz"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Optimize RBF weights with SPSA using the same rollout objective as "
            "tools/finetune_rbf_weights_onpolicy.py."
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
        "--parameter-scope",
        type=str,
        default=DEFAULT_PARAMETER_SCOPE,
        choices=["all", "core_6d", "stiffness", "damping"],
        help="Subset of RBF output parameters optimized by SPSA.",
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
        help="Objective assigned to failed rollouts or missing CSV data.",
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
        "--fresh",
        action="store_true",
        help="Start from base-config-path even if spsa_train/latest exists.",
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
        args.spsa_dir = args.result_dir / "spsa_train"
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
        if scope == "all":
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


def evaluate_candidate(
    *,
    args,
    candidate_dir: Path,
    label: str,
    eval_idx: int,
) -> dict:
    eval_dir = candidate_dir / f"eval_{eval_idx:02d}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = [candidate_dir / csv_name for csv_name in CSV_FILENAMES]
    rows_before = read_rows_by_run(csv_paths)
    run_ids_before = set(rows_before)

    child_env = os.environ.copy()
    child_env[RBF_RESULT_DIR_ENV_VAR] = str(candidate_dir)

    time.sleep(max(float(args.pre_reset_sleep_sec), 0.0))
    reset_result = run_child_process(
        label=f"{label}_eval{eval_idx:02d}_reset",
        command=[args.python, "-u", args.reset_script],
        input_text=args.reset_input,
        log_path=eval_dir / "01_reset_pre_rl.log",
        cwd=PROJECT_ROOT,
        dry_run=args.dry_run,
        env=child_env,
    )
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
    if objective_score is None or not sample_ok:
        objective_score = float(args.failure_objective)

    return {
        "label": label,
        "eval_idx": int(eval_idx),
        "success": bool(success),
        "objective_score": float(objective_score),
        "new_run_ids": new_run_ids,
        "reset_returncode": int(reset_result["returncode"]),
        "sample_returncode": None if sample_result is None else int(sample_result["returncode"]),
    }


def evaluate_candidate_repeated(*, args, candidate_dir: Path, label: str) -> dict:
    results = [
        evaluate_candidate(
            args=args,
            candidate_dir=candidate_dir,
            label=label,
            eval_idx=eval_idx,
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
        "generated_by": "tools/spsa_rbf_weights_onpolicy.py",
        "generated_at": now_string(),
        "spsa_iteration": int(iteration),
        "spsa_candidate": candidate_name,
        "spsa_ck": float(ck),
        "spsa_parameter_scope": args.parameter_scope,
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


def main():
    args = parse_args()
    resolve_paths(args)
    args.spsa_dir.mkdir(parents=True, exist_ok=True)

    start_config_path = args.base_config_path
    if args.latest_config_path.exists() and not args.fresh:
        start_config_path = args.latest_config_path
    resume_state = load_json_or_default(args.state_path, {}) if not args.fresh else {}
    source_payload, rbf_payload = load_rbf_config(start_config_path)
    current_weights = np.asarray(rbf_payload["weights"], dtype=np.float64)
    parameter_names = list(rbf_payload["parameter_names"])
    parameter_mask = build_parameter_mask(parameter_names, args.parameter_scope)
    weight_mask = build_weight_mask(current_weights, parameter_mask)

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
    print(f"parameter_scope={args.parameter_scope} | optimized_entries={int(np.sum(weight_mask))}")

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

        delta = rng.choice([-1.0, 1.0], size=current_weights.shape)
        delta = np.where(weight_mask, delta, 0.0)
        plus_weights = current_weights + ck * delta
        minus_weights = current_weights - ck * delta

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

        plus_eval = evaluate_candidate_repeated(
            args=args,
            candidate_dir=plus_dir,
            label=f"iter{iteration:04d}_plus",
        )
        minus_eval = evaluate_candidate_repeated(
            args=args,
            candidate_dir=minus_dir,
            label=f"iter{iteration:04d}_minus",
        )

        objective_plus = float(plus_eval["objective_score"])
        objective_minus = float(minus_eval["objective_score"])
        gradient_estimate = ((objective_plus - objective_minus) / (2.0 * ck)) * delta
        gradient_estimate = np.where(weight_mask, gradient_estimate, 0.0)

        raw_update = -ak * gradient_estimate
        max_abs_update = float(args.max_abs_weight_update)
        clipped_update = np.clip(raw_update, -max_abs_update, max_abs_update)
        clipped_update = np.where(weight_mask, clipped_update, 0.0)
        current_weights = current_weights + clipped_update

        update_metadata = {
            "generated_by": "tools/spsa_rbf_weights_onpolicy.py",
            "generated_at": now_string(),
            "spsa_iteration": int(iteration),
            "spsa_candidate": "latest_update",
            "spsa_ak": ak,
            "spsa_ck": ck,
            "spsa_objective_plus": objective_plus,
            "spsa_objective_minus": objective_minus,
            "spsa_parameter_scope": args.parameter_scope,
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
            "parameter_scope": args.parameter_scope,
            "parameter_names": parameter_names,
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
