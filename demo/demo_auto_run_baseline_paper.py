import argparse
import contextlib
import copy
import csv
import io
import json
import queue
import sys
import threading
import traceback
import time
from pathlib import Path

import numpy as np
import rclpy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from developsuit.DRL_utils import MLPActorDeployer  # noqa: E402


DEFAULT_BASELINE_ROLLOUT_CSV_STEM = "baseline_rollout_samples"
DEFAULT_MY_OPT_ROLLOUT_CSV_STEM = "my_opt_rollout_samples"
CSV_FILENAMES = (
    f"{DEFAULT_BASELINE_ROLLOUT_CSV_STEM}.csv",
    f"{DEFAULT_MY_OPT_ROLLOUT_CSV_STEM}.csv",
)
DEFAULT_PRE_RESET_SLEEP_SEC = 2.0  # 每轮reset前等待时间，给机器人和传感器状态留缓冲。
DEFAULT_SLEEP_BETWEEN_STEPS_SEC = 1.0  # reset完成到rollout开始之间等待的时间。
DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS = 2  # reset失败时最多重试次数。
DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC = 5.0  # reset重试之间等待的秒数。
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

DEFAULT_RESULT_DIR = PROJECT_ROOT / "result" / "baseline_paper_1"  # baseline测试结果根目录。
DEFAULT_AUTO_DIR = DEFAULT_RESULT_DIR / "auto_run_baseline"  # 自动评估的状态、汇总CSV和单次结果目录。
# DEFAULT_BASELINE_ACTOR_PATH = PROJECT_ROOT / "result" / "mlp_single_frame_2/actor_best.pth"  # 默认RL策略权重路径；切换网络架构时同步改成对应权重。
# DEFAULT_POLICY_ARCH = "mlp"  # baseline使用的RL策略网络架构；可选"mlp"或"tcn"。
DEFAULT_BASELINE_ACTOR_PATH = PROJECT_ROOT / "result" / "142/actor_best.pth"  # 默认RL策略权重路径；切换网络架构时同步改成对应权重。
DEFAULT_POLICY_ARCH = "tcn"  # baseline使用的RL策略网络架构；可选"mlp"或"tcn"。
DEFAULT_MLP_HISTORY_LEN = 1  # MLP策略使用当前单帧观测，输入维度为1*(12+6)=18。
DEFAULT_TCN_HISTORY_LEN = 8  # TCN策略使用的历史窗口长度，需要与对应TCN权重训练时一致。
DEFAULT_MLP_HIDDEN_DIM = 256  # MLP策略隐藏层宽度，需要与nn1.py训练权重一致。
DEFAULT_NUM_EVALS = 20  # 每次运行baseline评估的轮数。
DEFAULT_RANDOM_SEED = 7  # 随机reset位姿采样种子，保证评估序列可复现。

DEFAULT_OPTIMIZE_PERIOD_SEC = 0.05
DEFAULT_HORIZON_SEC = 0.2
DEFAULT_OBJECTIVE_W = 0.8
DEFAULT_DELTA_REGULARIZATION = 0.0e-5 
DEFAULT_DELTA_RATE_REGULARIZATION = 0.0e-4 
DEFAULT_ENABLE_FORCE_CLIP = False
DEFAULT_FORCE_CLIP = 10.0
DEFAULT_DELTA_K_MAX = [30.0] * 6
DEFAULT_DELTA_D_MAX = [80.0] * 6
DEFAULT_K_MIN = [40.0] * 6
DEFAULT_K_MAX = [220.0] * 6
DEFAULT_D_MIN = [120.0] * 6
DEFAULT_D_MAX = [600.0] * 6
DEFAULT_OPT_MAXITER = 30
DEFAULT_ENABLE_ONLINE_ADMITTANCE_OPTIMIZATION = False
DEFAULT_ENABLE_FREE_SPACE_TRACKING_COMPENSATION = False
DEFAULT_TRACKING_COMPENSATION_GAIN = [0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
DEFAULT_TRACKING_COMPENSATION_MAX = [0.01, 0.01, 0.005, 0.1, 0.1, 0.1]
DEFAULT_ENABLE_FORCE_XYZ_PLOT = True
DEFAULT_ENABLE_SERVO_LOOP_TRACE = True
DEFAULT_SERVO_LOOP_TRACE_DECIMATION = 1
DEFAULT_ENABLE_FINAL_NOMINAL_RESET = True
DEFAULT_FINAL_RESET_DELAY_SEC = 2.0
DEFAULT_VISE_POSE_XY_RANDOM_RADIUS_MIN = 0.00  # 每回合随机化 vise_pose_w 前两维的最小半径，单位 m。
DEFAULT_VISE_POSE_XY_RANDOM_RADIUS = 0.005  # 每回合随机化 vise_pose_w 前两维的最大半径，单位 m；0 表示关闭。


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run the paper baseline with the original RL policy and online "
            "optimization-based admittance residual compensation. No RBFNN is used."
        )
    )
    parser.add_argument(
        "--actor-path",
        type=Path,
        default=DEFAULT_BASELINE_ACTOR_PATH,
        help="Path to the actor checkpoint matching --policy-arch.",
    )
    parser.add_argument(
        "--policy-arch",
        choices=("mlp", "tcn"),
        default=DEFAULT_POLICY_ARCH,
        help="RL policy architecture used before the online admittance optimizer.",
    )
    parser.add_argument(
        "--mlp-history-len",
        type=int,
        default=DEFAULT_MLP_HISTORY_LEN,
        help="Observation history length used when --policy-arch=mlp.",
    )
    parser.add_argument(
        "--tcn-history-len",
        type=int,
        default=DEFAULT_TCN_HISTORY_LEN,
        help="Observation history length used when --policy-arch=tcn.",
    )
    parser.add_argument(
        "--mlp-hidden-dim",
        type=int,
        default=DEFAULT_MLP_HIDDEN_DIM,
        help="Hidden dimension for the nn1.py MLP actor.",
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--auto-dir", type=Path, default=DEFAULT_AUTO_DIR)
    parser.add_argument("--num-evals", type=int, default=DEFAULT_NUM_EVALS)
    parser.add_argument(
        "--max-loops",
        type=int,
        default=None,
        help="Compatibility alias for --num-evals.",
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
        "--keep-going-on-rollout-failure",
        action="store_true",
        help="Continue after a failed rollout instead of aborting the run.",
    )
    parser.add_argument("--optimize-period-sec", type=float, default=DEFAULT_OPTIMIZE_PERIOD_SEC)
    parser.add_argument("--horizon-sec", type=float, default=DEFAULT_HORIZON_SEC)
    parser.add_argument("--objective-w", type=float, default=DEFAULT_OBJECTIVE_W)
    parser.add_argument(
        "--delta-regularization",
        type=float,
        default=DEFAULT_DELTA_REGULARIZATION,
        help="L2 penalty on the online admittance residual delta_eta=[delta_K, delta_D].",
    )
    parser.add_argument(
        "--delta-rate-regularization",
        type=float,
        default=DEFAULT_DELTA_RATE_REGULARIZATION,
        help="L2 penalty on the change from the previous online admittance residual.",
    )
    parser.add_argument(
        "--enable-force-clip",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_FORCE_CLIP,
        help="Enable clipping the force/torque replay sequence before online optimization.",
    )
    parser.add_argument("--force-clip", type=float, default=DEFAULT_FORCE_CLIP)
    parser.add_argument("--delta-K-max", nargs="+", type=float, default=DEFAULT_DELTA_K_MAX)
    parser.add_argument("--delta-D-max", nargs="+", type=float, default=DEFAULT_DELTA_D_MAX)
    parser.add_argument("--K-min", nargs="+", type=float, default=DEFAULT_K_MIN)
    parser.add_argument("--K-max", nargs="+", type=float, default=DEFAULT_K_MAX)
    parser.add_argument("--D-min", nargs="+", type=float, default=DEFAULT_D_MIN)
    parser.add_argument("--D-max", nargs="+", type=float, default=DEFAULT_D_MAX)
    parser.add_argument("--opt-maxiter", type=int, default=DEFAULT_OPT_MAXITER)
    parser.add_argument(
        "--enable-online-admittance-optimization",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_ONLINE_ADMITTANCE_OPTIMIZATION,
        help=(
            "Enable online optimization-based admittance residual compensation. "
            "Use --no-enable-online-admittance-optimization to run the RL policy "
            "without online K/D optimization."
        ),
    )
    parser.add_argument(
        "--enable-free-space-tracking-compensation",
        action="store_true",
        default=DEFAULT_ENABLE_FREE_SPACE_TRACKING_COMPENSATION,
        help=(
            "Enable execution-error velocity compensation before contact. "
            "The compensation is disabled automatically once contact is detected."
        ),
    )
    parser.add_argument(
        "--tracking-compensation-gain",
        nargs="+",
        type=float,
        default=DEFAULT_TRACKING_COMPENSATION_GAIN,
        help=(
            "Scalar or 6D gain for free-space execution-error compensation "
            "[x, y, z, rx, ry, rz]."
        ),
    )
    parser.add_argument(
        "--tracking-compensation-max",
        nargs="+",
        type=float,
        default=DEFAULT_TRACKING_COMPENSATION_MAX,
        help=(
            "Scalar or 6D velocity cap for free-space execution-error compensation; "
            "translation in m/s and rotation in rad/s."
        ),
    )
    parser.add_argument(
        "--enable-force-xyz-plot",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_FORCE_XYZ_PLOT,
        help="Save Fx/Fy/Fz and force-norm plots after each rollout.",
    )
    parser.add_argument(
        "--enable-servo-loop-trace",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_SERVO_LOOP_TRACE,
        help="Record a servo-loop CSV including x_actual - nominal_vise at each logged servo tick.",
    )
    parser.add_argument(
        "--servo-loop-trace-decimation",
        type=int,
        default=DEFAULT_SERVO_LOOP_TRACE_DECIMATION,
        help="Write every Nth servo tick when servo loop trace is enabled.",
    )
    parser.add_argument(
        "--enable-final-nominal-reset",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_FINAL_NOMINAL_RESET,
        help="After all evaluations finish, reset once to a random initial pose with nominal vise_pose_w.",
    )
    parser.add_argument(
        "--final-reset-delay-sec",
        type=float,
        default=DEFAULT_FINAL_RESET_DELAY_SEC,
        help="Sleep before the final nominal reset.",
    )
    parser.add_argument(
        "--vise-pose-xy-random-radius",
        type=float,
        default=DEFAULT_VISE_POSE_XY_RANDOM_RADIUS,
        help=(
            "Maximum radius for randomizing vise_pose_w x/y around the nominal "
            "x/y position, in meters. Use 0 to disable."
        ),
    )
    parser.add_argument(
        "--vise-pose-xy-random-radius-min",
        type=float,
        default=DEFAULT_VISE_POSE_XY_RANDOM_RADIUS_MIN,
        help=(
            "Minimum radius for vise_pose_w x/y randomization, in meters. "
            "Together with --vise-pose-xy-random-radius this samples uniformly "
            "by area in an annulus."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exercise the auto-run control flow without moving the robot.",
    )
    args = parser.parse_args()
    if args.max_loops is not None:
        args.num_evals = int(args.max_loops)
    args.num_evals = max(1, int(args.num_evals))
    return args


def resolve_paths(args) -> None:
    args.actor_path = Path(args.actor_path)
    args.policy_arch = str(args.policy_arch).strip().lower()
    if args.policy_arch not in {"mlp", "tcn"}:
        raise ValueError("`policy_arch` must be either 'mlp' or 'tcn'.")
    args.mlp_history_len = max(1, int(args.mlp_history_len))
    args.tcn_history_len = max(1, int(args.tcn_history_len))
    args.mlp_hidden_dim = max(1, int(args.mlp_hidden_dim))
    args.result_dir = Path(args.result_dir)
    if Path(args.auto_dir) == DEFAULT_AUTO_DIR:
        args.auto_dir = args.result_dir / "auto_run_baseline"
    else:
        args.auto_dir = Path(args.auto_dir)
    args.summary_log_path = args.auto_dir / "baseline_summary.csv"
    args.state_path = args.auto_dir / "baseline_state.json"


def make_runner_compatible_args(args):
    args.enable_rbf_correction = False
    args.rollout_csv_stem = DEFAULT_BASELINE_ROLLOUT_CSV_STEM
    args.evals_per_candidate = int(args.num_evals)
    args.rollouts_per_update = int(args.num_evals)
    args.reset_node_check_max_attempts = max(1, int(args.reset_node_check_max_attempts))
    args.reset_node_check_retry_delay_sec = max(
        float(args.reset_node_check_retry_delay_sec),
        0.0,
    )
    args.pre_reset_sleep_sec = max(float(args.pre_reset_sleep_sec), 0.0)
    args.sleep_between_steps_sec = max(float(args.sleep_between_steps_sec), 0.0)
    args.force_clip = max(float(args.force_clip), 0.0)
    args.delta_regularization = max(float(args.delta_regularization), 0.0)
    args.delta_rate_regularization = max(
        float(args.delta_rate_regularization),
        0.0,
    )
    args.servo_loop_trace_decimation = max(
        1,
        int(args.servo_loop_trace_decimation),
    )
    args.failure_objective = float(
        getattr(args, "failure_objective", 100.0)
    )
    args.disable_rollout_objective = True
    args.final_reset_delay_sec = max(float(args.final_reset_delay_sec), 0.0)
    args.wrench_limit_objective_penalty = max(
        float(
            getattr(
                args,
                "wrench_limit_objective_penalty",
                80.0,
            )
        ),
        0.0,
    )
    args.vise_pose_xy_random_radius = max(
        float(args.vise_pose_xy_random_radius),
        0.0,
    )
    args.vise_pose_xy_random_radius_min = max(
        float(args.vise_pose_xy_random_radius_min),
        0.0,
    )
    if args.vise_pose_xy_random_radius <= 0.0:
        args.vise_pose_xy_random_radius_min = 0.0
    else:
        args.vise_pose_xy_random_radius_min = min(
            args.vise_pose_xy_random_radius_min,
            args.vise_pose_xy_random_radius,
        )
    return args


def _six_list(value, *, name: str) -> list[float]:
    parsed = np.asarray(value, dtype=np.float64).reshape(-1)
    if parsed.size == 1:
        parsed = np.full(6, float(parsed[0]), dtype=np.float64)
    if parsed.size != 6:
        raise ValueError(f"`{name}` must be scalar or length-6, got {parsed.size}.")
    return [float(item) for item in parsed]


def atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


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
    xy_radius_min: float = 0.0,
    rng,
) -> tuple[np.ndarray, list[float]]:
    vise_pose_w = np.asarray(nominal_vise_pose_w, dtype=np.float64).reshape(7).copy()
    xy_offset = np.zeros(2, dtype=np.float64)
    radius_max = max(float(xy_radius), 0.0)
    radius_min = min(max(float(xy_radius_min), 0.0), radius_max)
    if radius_max > 0.0:
        rho_sq = float(rng.uniform(radius_min * radius_min, radius_max * radius_max))
        rho = np.sqrt(max(rho_sq, 0.0))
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


def get_policy_history_len(args) -> int:
    if args.policy_arch == "mlp":
        return int(args.mlp_history_len)
    if args.policy_arch == "tcn":
        return int(args.tcn_history_len)
    raise ValueError(f"Unsupported policy_arch: {args.policy_arch!r}")


def get_policy_network_name(args) -> str:
    if args.policy_arch == "mlp":
        return "mlp_single_frame" if get_policy_history_len(args) == 1 else "mlp_last_frame"
    if args.policy_arch == "tcn":
        return f"tcn_history_{get_policy_history_len(args)}"
    raise ValueError(f"Unsupported policy_arch: {args.policy_arch!r}")


def build_baseline_env_config(args) -> dict:
    rollout = load_rollout_demo()
    total_steps = rollout.compute_total_steps(
        rollout.RUN_DURATION_SEC,
        rollout.POLICY_PERIOD_SEC,
    )
    env_config = copy.deepcopy(rollout.ENV_CONFIG)
    env_config["nominal_vise_pose_w"] = [
        float(value)
        for value in np.asarray(env_config["vise_pose_w"], dtype=np.float64).reshape(7)
    ]
    env_config["step_max"] = max(int(env_config.get("step_max", 0)), total_steps)
    env_config["history_len"] = get_policy_history_len(args)
    env_config["kin_obs_dim"] = 12
    env_config["force_obs_dim"] = 6
    env_config["action_dim"] = 12
    env_config["execution_error_compensation_gain_xyz"] = (
        _six_list(
            args.tracking_compensation_gain,
            name="tracking_compensation_gain",
        )
        if bool(args.enable_free_space_tracking_compensation)
        else [0.0] * 6
    )
    env_config["execution_error_compensation_max_mps_xyz"] = _six_list(
        args.tracking_compensation_max,
        name="tracking_compensation_max",
    )
    env_config["execution_error_compensation_clip_to_action_range"] = False
    env_config["execution_error_compensation_disable_during_contact"] = True
    env_config["servo_loop_trace_enabled"] = bool(args.enable_servo_loop_trace)
    env_config["servo_loop_trace_decimation"] = int(args.servo_loop_trace_decimation)
    env_config["servo_loop_trace_path"] = str(
        getattr(args, "servo_loop_trace_path", "")
    )
    env_config["servo_loop_trace_label"] = ""
    enable_online_opt = bool(args.enable_online_admittance_optimization)
    env_config["admittance_compensation_mode"] = (
        "online_admittance_opt" if enable_online_opt else "none"
    )
    env_config["online_admittance_optimization"] = {
        "enabled": enable_online_opt,
        "apply_to_control": enable_online_opt,
        "optimize_period_sec": float(args.optimize_period_sec),
        "horizon_sec": float(args.horizon_sec),
        "dt": float(env_config.get("admittance_dt", rollout.POLICY_PERIOD_SEC)),
        "objective_w": float(args.objective_w),
        "delta_regularization": float(args.delta_regularization),
        "delta_rate_regularization": float(args.delta_rate_regularization),
        "force_clip": float(args.force_clip) if bool(args.enable_force_clip) else None,
        "delta_k_max": _six_list(args.delta_K_max, name="delta_K_max"),
        "delta_d_max": _six_list(args.delta_D_max, name="delta_D_max"),
        "k_min": _six_list(args.K_min, name="K_min"),
        "k_max": _six_list(args.K_max, name="K_max"),
        "d_min": _six_list(args.D_min, name="D_min"),
        "d_max": _six_list(args.D_max, name="D_max"),
        "maxiter": int(args.opt_maxiter),
    }
    env_config["rbf_admittance_compensation"] = dict(
        env_config.get("rbf_admittance_compensation", {})
    )
    env_config["rbf_admittance_compensation"]["enabled"] = False
    env_config["rbf_admittance_compensation"]["apply_to_control"] = False
    env_config["rbf_config_paths"] = []
    env_config["rbf_cluster_config_path"] = ""
    return env_config

def build_baseline_policy_from_env(env, actor_path: Path, args, rollout):
    if args.policy_arch == "mlp":
        return MLPActorDeployer(
            state_dim=env.single_obs_dim,
            action_dim=env.action_dim,
            hidden_dim=int(args.mlp_hidden_dim),
            action_min=env.action_range[0],
            action_max=env.action_range[1],
            actor_path=actor_path,
            device=rollout.POLICY_DEVICE,
            deterministic=bool(env.config.get("deterministic", True)),
        )
    if args.policy_arch == "tcn":
        return rollout.build_policy_from_env(env, actor_path)
    raise ValueError(f"Unsupported policy_arch: {args.policy_arch!r}")


def candidate_csv_paths(candidate_dir: Path) -> list[Path]:
    return [Path(candidate_dir) / csv_name for csv_name in CSV_FILENAMES]


def resolve_candidate_csv_path(
    candidate_dir: Path,
    *,
    apply_to_control: bool,
    csv_stem: str | None = None,
) -> Path:
    del apply_to_control
    stem = DEFAULT_BASELINE_ROLLOUT_CSV_STEM if csv_stem is None else str(csv_stem)
    return Path(candidate_dir) / f"{stem}.csv"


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
        run_rows.sort(key=lambda row: int(float(row.get("step_idx", 0))))
    return rows_by_run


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
    import demo_reset_pre_rl as reset_demo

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
        except Exception as exc:  # noqa: BLE001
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
        for item in (reset_results or [])
        if item.get("error") is not None
    ]
    if errors:
        return errors[-1]
    return f"returncode={reset_result.get('returncode')}"


def sample_hit_wrench_limit(sample_result: dict | None) -> bool:
    if not sample_result:
        return False
    return "wrench_limit_stop" in str(sample_result.get("stop_reason", ""))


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
    rollout_csv_path = resolve_candidate_csv_path(
        candidate_dir,
        apply_to_control=args.enable_rbf_correction,
        csv_stem=getattr(args, "rollout_csv_stem", DEFAULT_BASELINE_ROLLOUT_CSV_STEM),
    )
    run_id = (
        f"{time.strftime('%Y%m%d_%H%M%S')}_"
        f"{int(time.time_ns() % 1_000_000_000):09d}"
    )
    csv_logger = rollout.RBFInputCsvLogger(
        rollout_csv_path,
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
            "csv_path": str(rollout_csv_path),
            "success": bool(success),
            "stop_reason": stop_reason,
            "step_count": int(step_count),
            "duration_sec": float(time.time() - start_time),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "returncode": 1,
            "run_id": run_id,
            "csv_path": str(rollout_csv_path),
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
    csv_paths = candidate_csv_paths(candidate_dir)
    rows_before = read_rows_by_run(csv_paths)
    run_ids_before = set(rows_before)

    if args.dry_run:
        if bool(getattr(args, "disable_rollout_objective", False)):
            objective_score = None
            objective_source = "not_computed"
        else:
            objective_score = float(args.failure_objective)
            objective_source = "dry_run"
        return {
            "label": label,
            "eval_idx": int(eval_idx),
            "success": False,
            "objective_score": objective_score,
            "objective_source": objective_source,
            "new_run_ids": [],
            "reset_returncode": 0,
            "reset_attempts": [],
            "reset_pose": reset_pose,
            "sample_returncode": 0,
            "sample_result": {"stop_reason": "dry_run"},
        }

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
            f"polluting evaluation. label={label}, eval_idx={eval_idx}, reason={reason}"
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
    if bool(getattr(args, "disable_rollout_objective", False)):
        objective_score = None
        objective_source = "not_computed"
    else:
        rollout_objective_fn = getattr(args, "rollout_objective_fn", None)
        if callable(rollout_objective_fn):
            objective_score = rollout_objective_fn(rows_after, new_run_ids)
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
        else:
            objective_score = None
            objective_source = "not_computed"

    return {
        "label": label,
        "eval_idx": int(eval_idx),
        "success": bool(sample_result and sample_result.get("success", False)),
        "objective_score": None if objective_score is None else float(objective_score),
        "objective_source": objective_source,
        "new_run_ids": new_run_ids,
        "reset_returncode": int(reset_result["returncode"]),
        "reset_attempts": reset_results,
        "reset_pose": reset_pose,
        "sample_returncode": None if sample_result is None else int(sample_result["returncode"]),
        "sample_result": sample_result,
    }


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
    if result.get("error"):
        return str(result["error"])
    return "not_reached"


def strip_rollout_objective_fields(result: dict) -> dict:
    result.pop("objective_score", None)
    result.pop("objective_source", None)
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


def append_summary_row(path: Path, row: dict) -> None:
    fieldnames = [
        "run_id",
        "started_at",
        "num_evals",
        "success_rate",
        "execution_time_mean_sec",
        "execution_time_max_sec",
        "execution_time_min_sec",
        "execution_time_std_sec",
        "peak_contact_force_mean",
        "peak_contact_force_max",
        "peak_contact_force_min",
        "peak_contact_force_std",
        "failure_reasons",
        "details_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size <= 0
    with path.open("a", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fieldnames})


def _summary_from_values(values: list[float]) -> dict:
    finite_values = [float(value) for value in values if np.isfinite(float(value))]
    if not finite_values:
        return {
            "count": 0,
            "mean": None,
            "max": None,
            "min": None,
            "std": None,
        }
    arr = np.asarray(finite_values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
        "std": float(np.std(arr)),
    }


def sample_execution_time_sec(result: dict) -> float | None:
    sample_result = result.get("sample_result") or {}
    duration = sample_result.get("duration_sec")
    try:
        parsed = float(duration)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def compute_execution_time_summary(rollout_results: list[dict]) -> dict:
    values = [
        duration
        for result in rollout_results
        for duration in [sample_execution_time_sec(result)]
        if duration is not None
    ]
    return _summary_from_values(values)


def _parse_csv_bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_float_or_nan(value) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return parsed if np.isfinite(parsed) else float("nan")


def _row_world_force_norm(row: dict) -> float:
    force = np.array(
        [_parse_float_or_nan(row.get(f"wrench_world_{idx}")) for idx in range(3)],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(force)):
        return float("nan")
    return float(np.linalg.norm(force))


def _row_world_wrench_norm(row: dict) -> float:
    direct_value = _parse_float_or_nan(row.get("wrench_world_norm"))
    if np.isfinite(direct_value):
        return float(direct_value)
    wrench = np.array(
        [_parse_float_or_nan(row.get(f"wrench_world_{idx}")) for idx in range(6)],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(wrench)):
        return float("nan")
    return float(np.linalg.norm(wrench))


def compute_peak_contact_force_summary(
    *,
    result_dir: Path,
    rollout_results: list[dict],
) -> dict:
    rows_by_run = read_rows_by_run(candidate_csv_paths(result_dir))
    per_rollout = []
    peak_force_values = []
    peak_wrench_values = []

    for result in rollout_results:
        run_ids = list(result.get("new_run_ids", []))
        run_rows = [
            row
            for run_id in run_ids
            for row in rows_by_run.get(str(run_id), [])
        ]
        contact_rows = [
            row for row in run_rows if _parse_csv_bool(row.get("rbf_contact_active", 0))
        ]
        selected_rows = contact_rows if contact_rows else run_rows
        force_norms = np.array(
            [_row_world_force_norm(row) for row in selected_rows],
            dtype=np.float64,
        )
        wrench_norms = np.array(
            [_row_world_wrench_norm(row) for row in selected_rows],
            dtype=np.float64,
        )
        force_norms = force_norms[np.isfinite(force_norms)]
        wrench_norms = wrench_norms[np.isfinite(wrench_norms)]
        peak_force = None if force_norms.size == 0 else float(np.max(force_norms))
        peak_wrench = None if wrench_norms.size == 0 else float(np.max(wrench_norms))
        if peak_force is not None:
            peak_force_values.append(peak_force)
        if peak_wrench is not None:
            peak_wrench_values.append(peak_wrench)
        per_rollout.append(
            {
                "eval_idx": int(result.get("eval_idx", len(per_rollout) + 1)),
                "run_ids": run_ids,
                "num_rows": int(len(run_rows)),
                "num_contact_rows": int(len(contact_rows)),
                "used_contact_rows": bool(contact_rows),
                "peak_contact_force_norm_world": peak_force,
                "peak_wrench_norm_world": peak_wrench,
            }
        )

    return {
        "definition": (
            "peak_contact_force_norm_world is max ||wrench_world[:3]|| over "
            "contact rows when rbf_contact_active is available, otherwise over "
            "all rows in the rollout."
        ),
        "force_norm_world": _summary_from_values(peak_force_values),
        "wrench_norm_world": _summary_from_values(peak_wrench_values),
        "per_rollout": per_rollout,
    }


def attach_eval_metrics_to_rollouts(
    *,
    rollout_results: list[dict],
    peak_contact_force_summary: dict,
) -> list[dict]:
    peak_by_eval = {
        int(item.get("eval_idx", idx + 1)): item
        for idx, item in enumerate(peak_contact_force_summary.get("per_rollout", []))
    }
    per_eval = []
    for idx, result in enumerate(rollout_results, start=1):
        eval_idx = int(result.get("eval_idx", idx))
        peak = peak_by_eval.get(eval_idx, {})
        sample_result = result.get("sample_result") or {}
        metrics = {
            "eval_idx": eval_idx,
            "success": bool(result.get("success", False)),
            "execution_time_sec": sample_execution_time_sec(result),
            "step_count": sample_result.get("step_count"),
            "peak_contact_force_norm_world": peak.get("peak_contact_force_norm_world"),
            "peak_wrench_norm_world": peak.get("peak_wrench_norm_world"),
            "num_force_rows": peak.get("num_rows"),
            "num_contact_force_rows": peak.get("num_contact_rows"),
            "used_contact_force_rows": peak.get("used_contact_rows"),
            "reason": describe_sample_stop_reason(result),
        }
        result["eval_metrics"] = metrics
        per_eval.append(metrics)
    return per_eval


def write_eval_metrics_csv(path: Path, per_eval_metrics: list[dict]) -> None:
    fieldnames = [
        "eval_idx",
        "success",
        "execution_time_sec",
        "step_count",
        "peak_contact_force_norm_world",
        "peak_wrench_norm_world",
        "num_force_rows",
        "num_contact_force_rows",
        "used_contact_force_rows",
        "reason",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_eval_metrics:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def plot_force_xyz_for_eval(
    *,
    result_dir: Path,
    run_dir: Path,
    eval_idx: int,
    result: dict,
) -> list[str]:
    import demo_auto_run_my_opt as my_opt_demo

    return my_opt_demo.plot_force_xyz_for_eval(
        result_dir=result_dir,
        run_dir=run_dir,
        eval_idx=eval_idx,
        result=result,
    )


def plot_force_norm_for_eval(
    *,
    result_dir: Path,
    run_dir: Path,
    eval_idx: int,
    result: dict,
) -> list[str]:
    import demo_auto_run_my_opt as my_opt_demo

    return my_opt_demo.plot_force_norm_for_eval(
        result_dir=result_dir,
        run_dir=run_dir,
        eval_idx=eval_idx,
        result=result,
    )


def make_nominal_final_reset_pose(*, nominal_vise_pose_w, rng) -> dict:
    reset_pose = sample_pre_rl_random_pose(rng)
    vise_pose_w = np.asarray(nominal_vise_pose_w, dtype=np.float64).reshape(7)
    reset_pose["vise_pose_w"] = [float(value) for value in vise_pose_w]
    reset_pose["vise_xy_offset"] = [0.0, 0.0]
    reset_pose["vise_xy_random_radius_min"] = 0.0
    reset_pose["vise_xy_random_radius"] = 0.0
    reset_pose["final_reset_target"] = "random_pre_rl_pose_with_nominal_vise"
    return reset_pose


def main():
    args = make_runner_compatible_args(parse_args())
    resolve_paths(args)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    args.auto_dir.mkdir(parents=True, exist_ok=True)

    run_id = time.strftime("baseline_%Y%m%d_%H%M%S")
    run_dir = args.auto_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    args.servo_loop_trace_path = run_dir / "servo_loop_trace.csv"
    atomic_write_json(
        run_dir / "baseline_config.json",
        {
            "run_id": run_id,
            "started_at": now_string(),
            "num_evals": int(args.num_evals),
            "random_seed": int(args.random_seed),
            "actor_path": str(args.actor_path),
            "policy_arch": args.policy_arch,
            "policy_network": get_policy_network_name(args),
            "policy_history_len": get_policy_history_len(args),
            "policy_single_obs_dim": 18,
            "policy_obs_dim": int(get_policy_history_len(args) * 18),
            "mlp_hidden_dim": int(args.mlp_hidden_dim),
            "rollout_csv_path": str(
                resolve_candidate_csv_path(
                    args.result_dir,
                    apply_to_control=args.enable_rbf_correction,
                    csv_stem=args.rollout_csv_stem,
                )
            ),
            "nominal_vise_pose_w": [
                float(value)
                for value in np.asarray(
                    load_rollout_demo().ENV_CONFIG["vise_pose_w"],
                    dtype=np.float64,
                ).reshape(7)
            ],
            "vise_pose_xy_randomization": {
                "radius_min": float(args.vise_pose_xy_random_radius_min),
                "radius_max": float(args.vise_pose_xy_random_radius),
                "sampling": "uniform_annulus_area",
            },
            "compensation_mode": (
                "online_admittance_opt"
                if bool(args.enable_online_admittance_optimization)
                else "none"
            ),
            "enable_online_admittance_optimization": bool(
                args.enable_online_admittance_optimization
            ),
            "free_space_tracking_compensation": {
                "enabled": bool(args.enable_free_space_tracking_compensation),
                "gain": (
                    _six_list(
                        args.tracking_compensation_gain,
                        name="tracking_compensation_gain",
                    )
                    if bool(args.enable_free_space_tracking_compensation)
                    else [0.0] * 6
                ),
                "max": _six_list(
                    args.tracking_compensation_max,
                    name="tracking_compensation_max",
                ),
                "clip_to_action_range": False,
                "disable_during_contact": True,
            },
            "enable_force_xyz_plot": bool(args.enable_force_xyz_plot),
            "enable_servo_loop_trace": bool(args.enable_servo_loop_trace),
            "servo_loop_trace_decimation": int(args.servo_loop_trace_decimation),
            "servo_loop_trace_path": str(args.servo_loop_trace_path),
            "enable_final_nominal_reset": bool(args.enable_final_nominal_reset),
            "final_reset_delay_sec": float(args.final_reset_delay_sec),
            "online_admittance_optimization": {
                "enabled": bool(args.enable_online_admittance_optimization),
                "apply_to_control": bool(args.enable_online_admittance_optimization),
                "optimize_period_sec": float(args.optimize_period_sec),
                "horizon_sec": float(args.horizon_sec),
                "objective_w": float(args.objective_w),
                "delta_regularization": float(args.delta_regularization),
                "delta_rate_regularization": float(args.delta_rate_regularization),
                "enable_force_clip": bool(args.enable_force_clip),
                "force_clip": float(args.force_clip) if bool(args.enable_force_clip) else None,
                "delta_K_max": _six_list(args.delta_K_max, name="delta_K_max"),
                "delta_D_max": _six_list(args.delta_D_max, name="delta_D_max"),
                "K_min": _six_list(args.K_min, name="K_min"),
                "K_max": _six_list(args.K_max, name="K_max"),
                "D_min": _six_list(args.D_min, name="D_min"),
                "D_max": _six_list(args.D_max, name="D_max"),
                "maxiter": int(args.opt_maxiter),
            },
        },
    )

    env = None
    policy = None
    rollout = load_rollout_demo()
    nominal_vise_pose_w = np.asarray(
        rollout.ENV_CONFIG["vise_pose_w"],
        dtype=np.float64,
    ).reshape(7)
    if not args.dry_run:
        env_config = build_baseline_env_config(args)
        nominal_vise_pose_w = np.asarray(
            env_config["vise_pose_w"],
            dtype=np.float64,
        ).reshape(7)
        env = rollout.RLEnv_Rbf_Comp(rollout.get_data_path, config=env_config)
        policy = build_baseline_policy_from_env(env, args.actor_path, args, rollout)
        placeholder_weights = np.asarray(
            env.rbf_admittance_compensator.weights,
            dtype=np.float64,
        )
    else:
        placeholder_weights = np.zeros((1, 1), dtype=np.float64)

    print("paper baseline auto-run mode: RL policy + online admittance optimization", flush=True)
    print(f"run_dir={run_dir}", flush=True)
    print(f"actor_path={args.actor_path}", flush=True)
    print(f"policy_arch={args.policy_arch}", flush=True)
    print(f"policy_network={get_policy_network_name(args)}", flush=True)
    print(f"policy_history_len={get_policy_history_len(args)}", flush=True)
    print(f"num_evals={args.num_evals}", flush=True)
    print(
        "enable_online_admittance_optimization="
        f"{bool(args.enable_online_admittance_optimization)}",
        flush=True,
    )
    print(f"objective_w={args.objective_w}", flush=True)
    print(f"delta_regularization={args.delta_regularization}", flush=True)
    print(
        f"delta_rate_regularization={args.delta_rate_regularization}",
        flush=True,
    )
    print(
        "force_clip="
        f"{float(args.force_clip) if bool(args.enable_force_clip) else 'disabled'}",
        flush=True,
    )
    print(
        "servo_loop_trace="
        f"{bool(args.enable_servo_loop_trace)} | "
        f"decimation={int(args.servo_loop_trace_decimation)} | "
        f"path={args.servo_loop_trace_path}",
        flush=True,
    )
    print(f"horizon_sec={args.horizon_sec}", flush=True)
    print(f"optimize_period_sec={args.optimize_period_sec}", flush=True)
    print(
        "vise_pose_xy_random_radius="
        f"[{float(args.vise_pose_xy_random_radius_min):.6f}, "
        f"{float(args.vise_pose_xy_random_radius):.6f}]",
        flush=True,
    )
    print(
        "free_space_tracking_compensation="
        f"{bool(args.enable_free_space_tracking_compensation)} | "
        f"gain={_six_list(args.tracking_compensation_gain, name='tracking_compensation_gain')} | "
        f"max={_six_list(args.tracking_compensation_max, name='tracking_compensation_max')}",
        flush=True,
    )

    rollout_results = []
    rng = np.random.default_rng(int(args.random_seed))
    try:
        for eval_idx in range(1, int(args.num_evals) + 1):
            reset_pose = sample_pre_rl_random_pose(rng)
            vise_pose_w, vise_xy_offset = sample_vise_pose_w_for_eval(
                nominal_vise_pose_w=nominal_vise_pose_w,
                xy_radius=float(args.vise_pose_xy_random_radius),
                xy_radius_min=float(args.vise_pose_xy_random_radius_min),
                rng=rng,
            )
            vise_pose_list = apply_vise_pose_w_for_eval(
                env=env,
                rollout=rollout,
                vise_pose_w=vise_pose_w,
            )
            reset_pose["vise_pose_w"] = vise_pose_list
            reset_pose["vise_xy_offset"] = vise_xy_offset
            reset_pose["vise_xy_random_radius_min"] = float(
                args.vise_pose_xy_random_radius_min
            )
            reset_pose["vise_xy_random_radius"] = float(args.vise_pose_xy_random_radius)
            print(
                f"[baseline eval {eval_idx}/{int(args.num_evals)}] "
                "start reset + rollout | "
                f"vise_xy=({vise_pose_list[0]:.6f}, {vise_pose_list[1]:.6f}) | "
                f"offset=({vise_xy_offset[0]:+.6f}, {vise_xy_offset[1]:+.6f})",
                flush=True,
            )
            try:
                if hasattr(env, "servo_loop_trace_label"):
                    env.servo_loop_trace_label = f"eval_{int(eval_idx):03d}"
                result = evaluate_candidate_in_process(
                    args=args,
                    env=env,
                    policy=policy,
                    candidate_dir=args.result_dir,
                    label=run_id,
                    eval_idx=eval_idx,
                    reset_pose=reset_pose,
                    weights=placeholder_weights,
                )
            except Exception as exc:  # noqa: BLE001
                if not args.keep_going_on_rollout_failure:
                    raise
                result = {
                    "label": run_id,
                    "eval_idx": int(eval_idx),
                    "success": False,
                    "new_run_ids": [],
                    "error": repr(exc),
                }
                print(f"[baseline eval {eval_idx}] failed: {result['error']}", flush=True)
            strip_rollout_objective_fields(result)
            rollout_results.append(result)
            if bool(args.enable_force_xyz_plot):
                try:
                    force_plot_paths = plot_force_xyz_for_eval(
                        result_dir=args.result_dir,
                        run_dir=run_dir,
                        eval_idx=eval_idx,
                        result=result,
                    )
                    force_norm_plot_paths = plot_force_norm_for_eval(
                        result_dir=args.result_dir,
                        run_dir=run_dir,
                        eval_idx=eval_idx,
                        result=result,
                    )
                    result["force_xyz_plot_paths"] = force_plot_paths
                    result["force_norm_plot_paths"] = force_norm_plot_paths
                    if force_plot_paths or force_norm_plot_paths:
                        print(
                            f"[baseline eval {eval_idx}/{int(args.num_evals)}] "
                            f"saved force xyz plots: {len(force_plot_paths)} | "
                            f"force norm plots: {len(force_norm_plot_paths)}",
                            flush=True,
                        )
                except Exception as plot_exc:  # noqa: BLE001
                    result["force_xyz_plot_error"] = repr(plot_exc)
                    print(
                        f"[baseline eval {eval_idx}/{int(args.num_evals)}] "
                        f"force plot failed: {repr(plot_exc)}",
                        flush=True,
                    )
            sample_result = result.get("sample_result") or {}
            print(
                f"[baseline eval {eval_idx}/{int(args.num_evals)}] "
                f"done | success={int(bool(result.get('success', False)))} | "
                f"steps={sample_result.get('step_count', 'NA')} | "
                f"reason={describe_sample_stop_reason(result)}",
                flush=True,
            )

        final_nominal_reset_result = None
        if bool(args.enable_final_nominal_reset) and not args.dry_run and env is not None:
            nominal_vise_pose_list = apply_vise_pose_w_for_eval(
                env=env,
                rollout=rollout,
                vise_pose_w=nominal_vise_pose_w,
            )
            final_reset_pose = make_nominal_final_reset_pose(
                nominal_vise_pose_w=nominal_vise_pose_list,
                rng=rng,
            )
            print(
                "[baseline final reset] start random initial reset with nominal vise | "
                f"vise_xy=({nominal_vise_pose_list[0]:.6f}, "
                f"{nominal_vise_pose_list[1]:.6f}) | offset=(+0.000000, +0.000000)",
                flush=True,
            )
            try:
                if float(args.final_reset_delay_sec) > 0.0:
                    time.sleep(float(args.final_reset_delay_sec))
                if hasattr(env, "servo_loop_trace_label"):
                    env.servo_loop_trace_label = "final_reset"
                run_pre_rl_reset_once(env, reset_pose=final_reset_pose)
                final_nominal_reset_result = {
                    "enabled": True,
                    "success": True,
                    "reset_pose": final_reset_pose,
                }
                print("[baseline final reset] done | success=1", flush=True)
            except Exception as reset_exc:  # noqa: BLE001
                final_nominal_reset_result = {
                    "enabled": True,
                    "success": False,
                    "reset_pose": final_reset_pose,
                    "error": repr(reset_exc),
                    "traceback": traceback.format_exc(),
                }
                print(
                    f"[baseline final reset] failed: {repr(reset_exc)}",
                    flush=True,
                )
        else:
            final_nominal_reset_result = {
                "enabled": bool(args.enable_final_nominal_reset),
                "success": None,
                "skipped": True,
                "reason": "dry_run_or_no_env" if bool(args.enable_final_nominal_reset) else "disabled",
            }

        success_values = [float(bool(item.get("success", False))) for item in rollout_results]
        success_rate = 0.0 if not success_values else float(np.mean(success_values))
        failure_reasons = summarize_failure_reasons(rollout_results)
        peak_contact_force_summary = compute_peak_contact_force_summary(
            result_dir=args.result_dir,
            rollout_results=rollout_results,
        )
        per_eval_metrics = attach_eval_metrics_to_rollouts(
            rollout_results=rollout_results,
            peak_contact_force_summary=peak_contact_force_summary,
        )
        execution_time_summary = compute_execution_time_summary(rollout_results)
        force_summary = peak_contact_force_summary["force_norm_world"]
        eval_metrics_path = run_dir / "eval_metrics.csv"
        write_eval_metrics_csv(eval_metrics_path, per_eval_metrics)
        details_path = run_dir / "baseline_results.json"
        atomic_write_json(
            details_path,
            {
                "run_id": run_id,
                "success_rate": success_rate,
                "failure_reasons": failure_reasons,
                "execution_time_summary": execution_time_summary,
                "peak_contact_force_summary": peak_contact_force_summary,
                "eval_metrics_csv": str(eval_metrics_path),
                "final_nominal_reset": final_nominal_reset_result,
                "rollouts": rollout_results,
            },
        )
        append_summary_row(
            args.summary_log_path,
            {
                "run_id": run_id,
                "started_at": now_string(),
                "num_evals": int(args.num_evals),
                "success_rate": f"{success_rate:.3f}",
                "execution_time_mean_sec": format_objective(execution_time_summary["mean"]),
                "execution_time_max_sec": format_objective(execution_time_summary["max"]),
                "execution_time_min_sec": format_objective(execution_time_summary["min"]),
                "execution_time_std_sec": format_objective(execution_time_summary["std"]),
                "peak_contact_force_mean": format_objective(force_summary["mean"]),
                "peak_contact_force_max": format_objective(force_summary["max"]),
                "peak_contact_force_min": format_objective(force_summary["min"]),
                "peak_contact_force_std": format_objective(force_summary["std"]),
                "failure_reasons": failure_reasons,
                "details_path": str(details_path),
            },
        )
        atomic_write_json(
            args.state_path,
            {
                "updated_at": now_string(),
                "status": "stopped",
                "run_id": run_id,
                "success_rate": success_rate,
                "failure_reasons": failure_reasons,
                "execution_time_summary": execution_time_summary,
                "peak_contact_force_summary": peak_contact_force_summary,
                "eval_metrics_csv": str(eval_metrics_path),
                "final_nominal_reset": final_nominal_reset_result,
                "details_path": str(details_path),
            },
        )
        print(
            f"baseline done | success_rate={success_rate:.3f} | "
            f"failures={failure_reasons or 'none'}",
            flush=True,
        )
        print(
            "peak_contact_force_norm_world | "
            f"mean={format_objective(force_summary['mean'])} | "
            f"max={format_objective(force_summary['max'])} | "
            f"min={format_objective(force_summary['min'])} | "
            f"std={format_objective(force_summary['std'])} | "
            f"count={int(force_summary['count'])}",
            flush=True,
        )
        print(
            "execution_time_sec | "
            f"mean={format_objective(execution_time_summary['mean'])} | "
            f"max={format_objective(execution_time_summary['max'])} | "
            f"min={format_objective(execution_time_summary['min'])} | "
            f"std={format_objective(execution_time_summary['std'])} | "
            f"count={int(execution_time_summary['count'])}",
            flush=True,
        )
        print(f"details={details_path}", flush=True)
        print(f"eval_metrics_csv={eval_metrics_path}", flush=True)
        print(f"summary_csv={args.summary_log_path}", flush=True)
        if bool(args.enable_servo_loop_trace):
            print(f"servo_loop_trace={args.servo_loop_trace_path}", flush=True)
    except Exception as exc:  # noqa: BLE001 - preserve the exact failure for unattended runs.
        error_payload = {
            "updated_at": now_string(),
            "status": "error",
            "run_id": run_id,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "completed_rollouts": rollout_results,
        }
        error_path = run_dir / "baseline_error.json"
        atomic_write_json(error_path, error_payload)
        atomic_write_json(args.state_path, {**error_payload, "error_path": str(error_path)})
        print(f"baseline fatal error: {repr(exc)}", flush=True)
        print(f"error_details={error_path}", flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
