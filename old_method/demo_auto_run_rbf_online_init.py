import argparse
import copy
import contextlib
import csv
import io
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_RBF_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_online_1"
DEFAULT_AUTO_DIR = DEFAULT_RBF_RESULT_DIR / "auto_run_init"
DEFAULT_BASE_CONFIG_FILENAMES = (
    "rbf_weight_init_supervised.json",
    "rbf_cluster_config.json",
)

DEFAULT_NUM_ROLLOUTS = 50  # direct RL 采样回合数，用于后续重新拟合 online RBF 初始 W。
DEFAULT_RANDOM_SEED = 7
DEFAULT_ENABLE_RBF_CORRECTION = False  # init 采样默认只记录 RBF 特征，不把 RBF 补偿施加到控制。
DEFAULT_RBF_USE_FEATURE_NORMALIZATION = True
DEFAULT_RBF_FEATURE_MODE = "windowed_wrench_velocity_error_5x12d"
DEFAULT_RBF_FEATURE_WINDOW_SIZE = 5
DEFAULT_RBF_FEATURE_SAMPLE_PERIOD_SEC = 0.005
DEFAULT_RBF_RESIDUAL_UPDATE_PERIOD_SEC = 0.025
DEFAULT_RBF_MIN_CONTACT_AGE_SEC = 0.025
DEFAULT_FAILURE_OBJECTIVE = 100.0
DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY = 80.0
DEFAULT_VISE_POSE_XY_RANDOM_RADIUS_MIN = 0.0
DEFAULT_VISE_POSE_XY_RANDOM_RADIUS = 0.003

DEFAULT_PRE_RESET_SLEEP_SEC = 2.0
DEFAULT_SLEEP_BETWEEN_STEPS_SEC = 1.0
DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS = 2
DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC = 5.0
CSV_FILENAMES = ("rbf_input_samples.csv", "rbf_input_samples_shadow.csv")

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
reset_demo = None


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Collect direct-RL rollouts for fitting the initial W of the online "
            "RBF admittance compensator. This script does not run on-policy "
            "finetuning; it only resets, rolls out the RL policy, and logs RBF "
            "input samples."
        )
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RBF_RESULT_DIR)
    parser.add_argument("--auto-dir", type=Path, default=DEFAULT_AUTO_DIR)
    parser.add_argument(
        "--base-config-path",
        type=Path,
        default=None,
        help=(
            "RBF config used to create centers/normalization for logging. Defaults "
            "to result-dir/rbf_weight_init_supervised.json, then rbf_cluster_config.json."
        ),
    )
    parser.add_argument("--num-rollouts", type=int, default=DEFAULT_NUM_ROLLOUTS)
    parser.add_argument(
        "--enable-rbf-correction",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_RBF_CORRECTION,
        help=(
            "Apply the loaded RBF residual during sampling. Keep disabled for "
            "pure direct-RL init data."
        ),
    )
    parser.add_argument(
        "--rbf-use-feature-normalization",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_RBF_USE_FEATURE_NORMALIZATION,
    )
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument(
        "--vise-pose-xy-random-radius-min",
        type=float,
        default=DEFAULT_VISE_POSE_XY_RANDOM_RADIUS_MIN,
        help="Minimum radius for vise xy annulus randomization in meters.",
    )
    parser.add_argument(
        "--vise-pose-xy-random-radius",
        type=float,
        default=DEFAULT_VISE_POSE_XY_RANDOM_RADIUS,
        help="Maximum radius for vise xy annulus randomization in meters.",
    )
    parser.add_argument("--failure-objective", type=float, default=DEFAULT_FAILURE_OBJECTIVE)
    parser.add_argument(
        "--wrench-limit-objective-penalty",
        type=float,
        default=DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY,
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
        "--keep-going-on-rollout-failure",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_rollout_demo():
    global rollout_demo
    if rollout_demo is None:
        import demo_rl_policy_run_rbf_comp2 as rollout_module

        rollout_demo = rollout_module
    return rollout_demo


def load_reset_demo():
    global reset_demo
    if reset_demo is None:
        import demo_reset_pre_rl as reset_module

        reset_demo = reset_module
    return reset_demo


def now_string() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2)
        file_obj.write("\n")
    tmp_path.replace(path)


def write_summary_row(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    file_exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def load_json_or_default(path: Path, default):
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def resolve_paths(args) -> None:
    args.result_dir = Path(args.result_dir).resolve()
    args.auto_dir = Path(args.auto_dir).resolve()
    args.run_dir = args.auto_dir / f"direct_rl_init_{time.strftime('%Y%m%d_%H%M%S')}"
    args.details_path = args.run_dir / "direct_rl_init_results.json"
    args.summary_log_path = args.auto_dir / "direct_rl_init_summary.csv"
    args.csv_path = resolve_candidate_csv_path(
        args.result_dir,
        apply_to_control=args.enable_rbf_correction,
    )


def candidate_csv_paths(candidate_dir: Path) -> list[Path]:
    candidate_dir = Path(candidate_dir)
    return [candidate_dir / name for name in CSV_FILENAMES]


def resolve_candidate_csv_path(candidate_dir: Path, *, apply_to_control: bool) -> Path:
    candidate_dir = Path(candidate_dir)
    return candidate_dir / (
        "rbf_input_samples.csv"
        if bool(apply_to_control)
        else "rbf_input_samples_shadow.csv"
    )


def read_rows_by_run(csv_paths: list[Path]) -> dict[str, list[dict]]:
    rows_by_run: dict[str, list[dict]] = {}
    for csv_path in csv_paths:
        csv_path = Path(csv_path)
        if not csv_path.exists():
            continue
        with csv_path.open("r", newline="", encoding="utf-8") as file_obj:
            reader = csv.DictReader(file_obj)
            for row in reader:
                run_id = str(row.get("run_id", "")).strip()
                if not run_id:
                    continue
                rows_by_run.setdefault(run_id, []).append(row)
    return rows_by_run


def _float_from_row(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def compute_rollout_score(rows_by_run: dict[str, list[dict]], run_ids: list[str]) -> float | None:
    scores = []
    for run_id in run_ids:
        rows = rows_by_run.get(run_id, [])
        if not rows:
            continue
        wrench_norms = [_float_from_row(row, "wrench_world_norm") for row in rows]
        vel_norms = [_float_from_row(row, "velocity_error_norm") for row in rows]
        peak_force = max(wrench_norms) if wrench_norms else 0.0
        mean_vel = float(np.mean(vel_norms)) if vel_norms else 0.0
        # 这里的 score 只用于快速查看采样质量，不参与任何 on-policy 更新。
        scores.append(0.01 * peak_force + mean_vel)
    return None if not scores else float(np.mean(scores))


def summarize_peak_contact_force(rows_by_run: dict[str, list[dict]], run_ids: list[str]) -> dict:
    peaks = []
    for run_id in run_ids:
        rows = rows_by_run.get(run_id, [])
        if not rows:
            continue
        values = [_float_from_row(row, "wrench_world_norm") for row in rows]
        if values:
            peaks.append(float(max(values)))
    if not peaks:
        return {"count": 0}
    peaks_array = np.asarray(peaks, dtype=np.float64)
    return {
        "count": int(peaks_array.size),
        "mean": float(np.mean(peaks_array)),
        "max": float(np.max(peaks_array)),
        "min": float(np.min(peaks_array)),
        "std": float(np.std(peaks_array)),
    }


def normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quat))
    if norm <= 0.0:
        raise ValueError("Quaternion norm is zero.")
    quat = quat / norm
    if quat[0] < 0.0:
        quat = -quat
    return quat


def quat_multiply_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.asarray(q1, dtype=np.float64).reshape(4)
    w2, x2, y2, z2 = np.asarray(q2, dtype=np.float64).reshape(4)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def sample_weighted_cone_tilt(rng, tilt_range: np.ndarray) -> float:
    low, high = np.asarray(tilt_range, dtype=np.float64).reshape(2)
    low = abs(float(low))
    high = abs(float(high))
    if high < low:
        low, high = high, low
    if high <= 0.0:
        return 0.0
    u = float(rng.uniform(0.0, 1.0))
    return float(np.sqrt(low * low + u * (high * high - low * low)))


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
    xy_radius_min: float,
    xy_radius_max: float,
    rng,
) -> tuple[np.ndarray, list[float]]:
    vise_pose_w = np.asarray(nominal_vise_pose_w, dtype=np.float64).reshape(7).copy()
    xy_offset = np.zeros(2, dtype=np.float64)
    radius_min = max(float(xy_radius_min), 0.0)
    radius_max = max(float(xy_radius_max), radius_min)
    if radius_max > 0.0:
        rho = float(np.sqrt(rng.uniform(radius_min * radius_min, radius_max * radius_max)))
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
        xy_radius_min=float(args.vise_pose_xy_random_radius_min),
        xy_radius_max=float(args.vise_pose_xy_random_radius),
        rng=rng,
    )
    vise_pose_list = apply_vise_pose_w_for_eval(
        env=env,
        rollout=rollout,
        vise_pose_w=vise_pose_w,
    )
    reset_pose["vise_pose_w"] = vise_pose_list
    reset_pose["vise_xy_offset"] = vise_xy_offset
    reset_pose["vise_xy_random_radius_min"] = float(args.vise_pose_xy_random_radius_min)
    reset_pose["vise_xy_random_radius"] = float(args.vise_pose_xy_random_radius)
    return vise_pose_list, vise_xy_offset


def apply_rbf_json_defaults(rbf_config: dict, *, use_feature_normalization: bool) -> dict:
    rbf_config = copy.deepcopy(rbf_config)
    rbf_config["enabled"] = True
    rbf_config["apply_to_control"] = False
    rbf_config["use_feature_normalization"] = bool(use_feature_normalization)
    rbf_config["feature_mode"] = DEFAULT_RBF_FEATURE_MODE
    rbf_config["feature_window_size"] = int(DEFAULT_RBF_FEATURE_WINDOW_SIZE)
    rbf_config["feature_sample_period_sec"] = float(DEFAULT_RBF_FEATURE_SAMPLE_PERIOD_SEC)
    rbf_config["residual_update_period_sec"] = float(DEFAULT_RBF_RESIDUAL_UPDATE_PERIOD_SEC)
    rbf_config["min_contact_age_sec"] = float(DEFAULT_RBF_MIN_CONTACT_AGE_SEC)
    return rbf_config


def resolve_base_config_path(args) -> Path | None:
    if args.base_config_path is not None:
        path = Path(args.base_config_path).resolve()
        return path if path.exists() else path
    for filename in DEFAULT_BASE_CONFIG_FILENAMES:
        candidate = args.result_dir / filename
        if candidate.exists():
            return candidate
    return None


def build_runtime_env_config(args) -> tuple[dict, Path | None]:
    rollout = load_rollout_demo()
    total_steps = rollout.compute_total_steps(
        rollout.RUN_DURATION_SEC,
        rollout.POLICY_PERIOD_SEC,
    )
    env_config = copy.deepcopy(rollout.ENV_CONFIG)
    env_config["step_max"] = max(int(env_config.get("step_max", 0)), total_steps)
    start_config_path = resolve_base_config_path(args)
    loaded_rbf_config, loaded_rbf_config_path = rollout.load_rbf_cluster_config(
        config_paths=[] if start_config_path is None else [start_config_path],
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


def run_quiet_motion(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def run_pre_rl_reset_once(env, *, reset_pose: dict) -> None:
    reset_module = load_reset_demo()
    reset_module._reset_env(
        env,
        reset_joint_pose=False,
        reset_gripper=False,
        timeout_sec=reset_module.RESET_MOTION_TIMEOUT_SEC,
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
    run_quiet_motion(reset_module._move_arm_to_eef_pose_world, env, above_pose_w)
    run_quiet_motion(
        reset_module._move_arm_to_eef_pose_world,
        env,
        np.asarray(reset_pose["target_eef_pose_w"], dtype=np.float64),
    )
    env.reset(
        reset_joint_pose=False,
        reset_gripper=False,
        capture_wrench_bias=True,
        timeout_sec=reset_module.RESET_MOTION_TIMEOUT_SEC,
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
        except Exception as exc:  # noqa: BLE001 - allow configured retry.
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
    errors = [
        str(item.get("error"))
        for item in reset_results
        if item.get("error") is not None
    ]
    if errors:
        return errors[-1]
    return f"returncode={reset_result.get('returncode')}"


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
    except Exception as exc:  # noqa: BLE001 - keep partial CSV for diagnosis.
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


def describe_sample_stop_reason(result: dict) -> str:
    sample_result = result.get("sample_result") or {}
    if sample_result.get("stop_reason"):
        return str(sample_result["stop_reason"])
    if sample_result.get("error"):
        return f"sample_error: {sample_result['error']}"
    if bool(result.get("success", False)):
        return "success"
    if result.get("objective_source") == "dry_run":
        return "dry_run"
    return "unknown"


def sample_hit_wrench_limit(sample_result: dict | None) -> bool:
    if not sample_result:
        return False
    return "wrench_limit_stop" in str(sample_result.get("stop_reason", ""))


def evaluate_direct_rollout(
    *,
    args,
    env,
    policy,
    label: str,
    eval_idx: int,
    reset_pose: dict | None,
) -> dict:
    csv_paths = candidate_csv_paths(args.result_dir)
    rows_before = read_rows_by_run(csv_paths)
    run_ids_before = set(rows_before)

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
            "Reset failed after all retry attempts; aborting direct-RL init "
            f"sampling. label={label}, eval_idx={eval_idx}, reason={reason}"
        )

    time.sleep(max(float(args.sleep_between_steps_sec), 0.0))
    sample_result = run_policy_rollout_in_process(
        args=args,
        env=env,
        policy=policy,
        candidate_dir=args.result_dir,
        label=label,
        eval_idx=eval_idx,
    )

    rows_after = read_rows_by_run(csv_paths)
    new_run_ids = sorted(set(rows_after) - run_ids_before)
    objective_score = compute_rollout_score(rows_after, new_run_ids)
    objective_source = "rollout_csv"
    if objective_score is None:
        objective_score = float(args.failure_objective)
        objective_source = "failure_objective_no_valid_rollout"
    elif sample_hit_wrench_limit(sample_result):
        objective_score = float(objective_score) + float(
            args.wrench_limit_objective_penalty
        )
        objective_source = (
            "rollout_csv+wrench_limit_penalty"
            f"({float(args.wrench_limit_objective_penalty):.3f})"
        )

    return {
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


def summarize_failure_reasons(rollout_results: list[dict]) -> str:
    reasons = []
    for result in rollout_results:
        if bool(result.get("success", False)):
            continue
        reasons.append(describe_sample_stop_reason(result))
    if not reasons:
        return ""
    counts = {}
    for reason in reasons:
        counts[reason] = counts.get(reason, 0) + 1
    return "; ".join(f"{reason} x{count}" for reason, count in sorted(counts.items()))


def format_objective(value) -> str:
    if value is None:
        return "n/a"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(value):
        return "n/a"
    return f"{value:.6f}"


def main():
    args = parse_args()
    resolve_paths(args)
    if int(args.num_rollouts) <= 0:
        raise ValueError("`num_rollouts` must be positive.")
    args.vise_pose_xy_random_radius_min = max(
        float(args.vise_pose_xy_random_radius_min),
        0.0,
    )
    args.vise_pose_xy_random_radius = max(
        float(args.vise_pose_xy_random_radius),
        args.vise_pose_xy_random_radius_min,
    )
    args.result_dir.mkdir(parents=True, exist_ok=True)
    args.auto_dir.mkdir(parents=True, exist_ok=True)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    env = None
    policy = None
    rollout = load_rollout_demo()
    args.nominal_vise_pose_w = [
        float(value)
        for value in np.asarray(rollout.ENV_CONFIG["vise_pose_w"], dtype=np.float64).reshape(7)
    ]

    print("RBF online init mode: direct RL sampling only")
    print(f"result_dir={args.result_dir}")
    print(f"run_dir={args.run_dir}")
    print(f"csv_path={args.csv_path}")
    print(f"num_rollouts={args.num_rollouts}")
    print(f"enable_rbf_correction={args.enable_rbf_correction}")
    print(f"rbf_use_feature_normalization={args.rbf_use_feature_normalization}")
    print(
        "vise_pose_xy_random_radius="
        f"[{float(args.vise_pose_xy_random_radius_min):.6f}, "
        f"{float(args.vise_pose_xy_random_radius):.6f}]"
    )

    try:
        if not args.dry_run:
            env_config, loaded_rbf_config_path = build_runtime_env_config(args)
            args.nominal_vise_pose_w = [
                float(value)
                for value in np.asarray(env_config["vise_pose_w"], dtype=np.float64).reshape(7)
            ]
            env = rollout.RLEnv_Rbf_Comp(rollout.get_data_path, config=env_config)
            policy = rollout.build_policy_from_env(env, rollout.ACTOR_PATH)
            print(f"runtime_rbf_config={loaded_rbf_config_path}")
            print(f"actor_path={rollout.ACTOR_PATH}")
            print(f"policy_history_len={env.history_len}")

        rng = np.random.default_rng(int(args.random_seed))
        rollout_results = []
        for rollout_idx in range(1, int(args.num_rollouts) + 1):
            reset_pose = sample_pre_rl_random_pose(rng)
            vise_pose_list, vise_xy_offset = prepare_vise_pose_for_rollout(
                args=args,
                env=env,
                rng=rng,
                reset_pose=reset_pose,
            )
            print(
                f"[direct rl init {rollout_idx}/{args.num_rollouts}] "
                f"start | vise_xy=({vise_pose_list[0]:.6f}, {vise_pose_list[1]:.6f}) | "
                f"offset=({vise_xy_offset[0]:+.6f}, {vise_xy_offset[1]:+.6f})"
            )
            try:
                result = evaluate_direct_rollout(
                    args=args,
                    env=env,
                    policy=policy,
                    label="direct_rl_init",
                    eval_idx=rollout_idx,
                    reset_pose=reset_pose,
                )
            except Exception as exc:  # noqa: BLE001
                if not bool(args.keep_going_on_rollout_failure):
                    raise
                result = {
                    "label": "direct_rl_init",
                    "eval_idx": int(rollout_idx),
                    "success": False,
                    "objective_score": float(args.failure_objective),
                    "objective_source": "rollout_exception",
                    "new_run_ids": [],
                    "error": repr(exc),
                    "reset_pose": reset_pose,
                }
            rollout_results.append(result)
            sample_result = result.get("sample_result") or {}
            print(
                f"[direct rl init {rollout_idx}/{args.num_rollouts}] done | "
                f"success={int(bool(result.get('success', False)))} | "
                f"J={format_objective(result.get('objective_score'))} | "
                f"source={result.get('objective_source')} | "
                f"steps={sample_result.get('step_count', '')} | "
                f"reason={describe_sample_stop_reason(result)}"
            )

        new_run_ids = sorted(
            {
                run_id
                for result in rollout_results
                for run_id in result.get("new_run_ids", [])
            }
        )
        rows_by_run = read_rows_by_run(candidate_csv_paths(args.result_dir))
        peak_force_summary = summarize_peak_contact_force(rows_by_run, new_run_ids)
        objective_scores = [
            float(item["objective_score"])
            for item in rollout_results
            if np.isfinite(float(item.get("objective_score", np.nan)))
        ]
        objective_mean = None if not objective_scores else float(np.mean(objective_scores))
        success_rate = (
            float(np.mean([bool(item.get("success", False)) for item in rollout_results]))
            if rollout_results
            else 0.0
        )
        failure_reasons = summarize_failure_reasons(rollout_results)
        details = {
            "generated_by": "demo/demo_auto_run_rbf_online_init.py",
            "generated_at": now_string(),
            "mode": "direct_rl_init_sampling",
            "result_dir": str(args.result_dir),
            "csv_path": str(args.csv_path),
            "num_rollouts": int(args.num_rollouts),
            "enable_rbf_correction": bool(args.enable_rbf_correction),
            "rbf_use_feature_normalization": bool(args.rbf_use_feature_normalization),
            "new_run_ids": new_run_ids,
            "objective_mean": objective_mean,
            "success_rate": success_rate,
            "failure_reasons": failure_reasons,
            "peak_contact_force_norm_world": peak_force_summary,
            "vise_pose_xy_randomization": {
                "radius_min": float(args.vise_pose_xy_random_radius_min),
                "radius_max": float(args.vise_pose_xy_random_radius),
                "sampling": "uniform_annulus",
                "nominal_vise_pose_w": list(args.nominal_vise_pose_w),
            },
            "rollouts": rollout_results,
        }
        atomic_write_json(args.details_path, details)
        write_summary_row(
            args.summary_log_path,
            {
                "generated_at": details["generated_at"],
                "run_dir": str(args.run_dir),
                "csv_path": str(args.csv_path),
                "num_rollouts": int(args.num_rollouts),
                "new_runs": len(new_run_ids),
                "objective_mean": format_objective(objective_mean),
                "success_rate": f"{success_rate:.6f}",
                "failure_reasons": failure_reasons,
                "peak_force_mean": peak_force_summary.get("mean", ""),
                "peak_force_max": peak_force_summary.get("max", ""),
                "enable_rbf_correction": int(bool(args.enable_rbf_correction)),
            },
        )
        print(
            f"direct rl init done | J={format_objective(objective_mean)} | "
            f"success_rate={success_rate:.3f} | failures={failure_reasons or 'none'}"
        )
        if peak_force_summary.get("count", 0):
            print(
                "peak_contact_force_norm_world | "
                f"mean={peak_force_summary['mean']:.6f} | "
                f"max={peak_force_summary['max']:.6f} | "
                f"min={peak_force_summary['min']:.6f} | "
                f"std={peak_force_summary['std']:.6f} | "
                f"count={peak_force_summary['count']}"
            )
        print(f"details={args.details_path}")
        print(f"summary_csv={args.summary_log_path}")
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
