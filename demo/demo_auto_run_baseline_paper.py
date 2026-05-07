import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import rclpy

import demo_auto_run_rbf_onpolicy_paper as paper
from developsuit.DRL_utils import MLPActorDeployer


PROJECT_ROOT = paper.PROJECT_ROOT

DEFAULT_RESULT_DIR = PROJECT_ROOT / "result" / "baseline_paper_1"  # baseline测试结果根目录。
DEFAULT_AUTO_DIR = DEFAULT_RESULT_DIR / "auto_run_baseline"  # 自动评估的状态、汇总CSV和单次结果目录。
DEFAULT_BASELINE_ACTOR_PATH = Path("/home/yinwz4/vscode_project/peg_in_hole_rl_ywz/result/warp_train_baseline/mlp_single_frame_1/actor.pth")  # 默认RL策略权重路径；切换网络架构时同步改成对应权重。
DEFAULT_POLICY_ARCH = "mlp"  # baseline使用的RL策略网络架构；可选"mlp"或"tcn"。
DEFAULT_MLP_HISTORY_LEN = 1  # MLP策略使用当前单帧观测，输入维度为1*(12+6)=18。
DEFAULT_TCN_HISTORY_LEN = 8  # TCN策略使用的历史窗口长度，需要与对应TCN权重训练时一致。
DEFAULT_MLP_HIDDEN_DIM = 256  # MLP策略隐藏层宽度，需要与nn1.py训练权重一致。
DEFAULT_NUM_EVALS = 10  # 每次运行baseline评估的轮数。
DEFAULT_RANDOM_SEED = 7  # 随机reset位姿采样种子，保证评估序列可复现。
DEFAULT_FAILURE_OBJECTIVE = paper.DEFAULT_FAILURE_OBJECTIVE  # 单轮异常或失败时写入的默认目标函数惩罚值。
DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY = paper.DEFAULT_WRENCH_LIMIT_OBJECTIVE_PENALTY  # 因力阈值停止时额外加入目标函数的惩罚项。
DEFAULT_PRE_RESET_SLEEP_SEC = paper.DEFAULT_PRE_RESET_SLEEP_SEC  # 每轮reset前等待时间，给机器人和传感器状态留缓冲。
DEFAULT_SLEEP_BETWEEN_STEPS_SEC = paper.DEFAULT_SLEEP_BETWEEN_STEPS_SEC  # 自动评估流程中相邻步骤之间的额外等待时间。
DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS = paper.DEFAULT_RESET_NODE_CHECK_MAX_ATTEMPTS  # 检查reset节点可用性的最大重试次数。
DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC = paper.DEFAULT_RESET_NODE_CHECK_RETRY_DELAY_SEC  # reset节点检查失败后的重试间隔。

DEFAULT_OPTIMIZE_PERIOD_SEC = 0.2
DEFAULT_HORIZON_SEC = 0.2
DEFAULT_OBJECTIVE_W = 0.4
DEFAULT_FORCE_CLIP = 10.0
DEFAULT_DELTA_K_MAX = [30.0] * 6
DEFAULT_DELTA_D_MAX = [80.0] * 6
DEFAULT_K_MIN = [40.0] * 6
DEFAULT_K_MAX = [220.0] * 6
DEFAULT_D_MIN = [120.0] * 6
DEFAULT_D_MAX = [600.0] * 6
DEFAULT_OPT_MAXITER = 30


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
        action="store_true",
        help="Continue after a failed rollout instead of aborting the run.",
    )
    parser.add_argument("--optimize-period-sec", type=float, default=DEFAULT_OPTIMIZE_PERIOD_SEC)
    parser.add_argument("--horizon-sec", type=float, default=DEFAULT_HORIZON_SEC)
    parser.add_argument("--objective-w", type=float, default=DEFAULT_OBJECTIVE_W)
    parser.add_argument("--force-clip", type=float, default=DEFAULT_FORCE_CLIP)
    parser.add_argument("--delta-K-max", nargs="+", type=float, default=DEFAULT_DELTA_K_MAX)
    parser.add_argument("--delta-D-max", nargs="+", type=float, default=DEFAULT_DELTA_D_MAX)
    parser.add_argument("--K-min", nargs="+", type=float, default=DEFAULT_K_MIN)
    parser.add_argument("--K-max", nargs="+", type=float, default=DEFAULT_K_MAX)
    parser.add_argument("--D-min", nargs="+", type=float, default=DEFAULT_D_MIN)
    parser.add_argument("--D-max", nargs="+", type=float, default=DEFAULT_D_MAX)
    parser.add_argument("--opt-maxiter", type=int, default=DEFAULT_OPT_MAXITER)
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
    args.evals_per_candidate = int(args.num_evals)
    args.rollouts_per_update = int(args.num_evals)
    args.reset_node_check_max_attempts = max(1, int(args.reset_node_check_max_attempts))
    args.reset_node_check_retry_delay_sec = max(
        float(args.reset_node_check_retry_delay_sec),
        0.0,
    )
    args.pre_reset_sleep_sec = max(float(args.pre_reset_sleep_sec), 0.0)
    args.sleep_between_steps_sec = max(float(args.sleep_between_steps_sec), 0.0)
    args.failure_objective = float(args.failure_objective)
    args.wrench_limit_objective_penalty = max(
        float(args.wrench_limit_objective_penalty),
        0.0,
    )
    return args


def _six_list(value, *, name: str) -> list[float]:
    parsed = np.asarray(value, dtype=np.float64).reshape(-1)
    if parsed.size == 1:
        parsed = np.full(6, float(parsed[0]), dtype=np.float64)
    if parsed.size != 6:
        raise ValueError(f"`{name}` must be scalar or length-6, got {parsed.size}.")
    return [float(item) for item in parsed]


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
    rollout = paper.load_rollout_demo()
    total_steps = rollout.compute_total_steps(
        rollout.RUN_DURATION_SEC,
        rollout.POLICY_PERIOD_SEC,
    )
    env_config = copy.deepcopy(rollout.ENV_CONFIG)
    env_config["step_max"] = max(int(env_config.get("step_max", 0)), total_steps)
    env_config["history_len"] = get_policy_history_len(args)
    env_config["kin_obs_dim"] = 12
    env_config["force_obs_dim"] = 6
    env_config["action_dim"] = 12
    env_config["admittance_compensation_mode"] = "online_admittance_opt"
    env_config["online_admittance_optimization"] = {
        "enabled": True,
        "apply_to_control": True,
        "optimize_period_sec": float(args.optimize_period_sec),
        "horizon_sec": float(args.horizon_sec),
        "dt": float(env_config.get("admittance_dt", rollout.POLICY_PERIOD_SEC)),
        "objective_w": float(args.objective_w),
        "force_clip": float(args.force_clip),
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


def append_summary_row(path: Path, row: dict) -> None:
    fieldnames = [
        "run_id",
        "started_at",
        "num_evals",
        "objective_mean",
        "success_rate",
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


def main():
    args = make_runner_compatible_args(parse_args())
    resolve_paths(args)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    args.auto_dir.mkdir(parents=True, exist_ok=True)

    run_id = time.strftime("baseline_%Y%m%d_%H%M%S")
    run_dir = args.auto_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    paper.atomic_write_json(
        run_dir / "baseline_config.json",
        {
            "run_id": run_id,
            "started_at": paper.now_string(),
            "num_evals": int(args.num_evals),
            "random_seed": int(args.random_seed),
            "actor_path": str(args.actor_path),
            "policy_arch": args.policy_arch,
            "policy_network": get_policy_network_name(args),
            "policy_history_len": get_policy_history_len(args),
            "policy_single_obs_dim": 18,
            "policy_obs_dim": int(get_policy_history_len(args) * 18),
            "mlp_hidden_dim": int(args.mlp_hidden_dim),
            "compensation_mode": "online_admittance_opt",
            "online_admittance_optimization": {
                "optimize_period_sec": float(args.optimize_period_sec),
                "horizon_sec": float(args.horizon_sec),
                "objective_w": float(args.objective_w),
                "force_clip": float(args.force_clip),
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
    if not args.dry_run:
        rollout = paper.load_rollout_demo()
        env_config = build_baseline_env_config(args)
        env = rollout.RLEnv_Rbf_Comp(rollout.get_data_path, config=env_config)
        policy = build_baseline_policy_from_env(env, args.actor_path, args, rollout)
        placeholder_weights = np.asarray(
            env.rbf_admittance_compensator.weights,
            dtype=np.float64,
        )
    else:
        placeholder_weights = np.zeros((1, 1), dtype=np.float64)

    print("paper baseline auto-run mode: RL policy + online admittance optimization")
    print(f"run_dir={run_dir}")
    print(f"actor_path={args.actor_path}")
    print(f"policy_arch={args.policy_arch}")
    print(f"policy_network={get_policy_network_name(args)}")
    print(f"policy_history_len={get_policy_history_len(args)}")
    print(f"num_evals={args.num_evals}")
    print(f"objective_w={args.objective_w}")
    print(f"horizon_sec={args.horizon_sec}")
    print(f"optimize_period_sec={args.optimize_period_sec}")

    rollout_results = []
    rng = np.random.default_rng(int(args.random_seed))
    try:
        for eval_idx in range(1, int(args.num_evals) + 1):
            reset_pose = paper.sample_pre_rl_random_pose(rng)
            try:
                result = paper.evaluate_candidate_in_process(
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
                    "objective_score": float(args.failure_objective),
                    "objective_source": "rollout_exception",
                    "new_run_ids": [],
                    "error": repr(exc),
                }
                print(f"[baseline eval {eval_idx}] failed: {result['error']}")
            rollout_results.append(result)

        objective_scores = [
            float(item["objective_score"])
            for item in rollout_results
            if np.isfinite(float(item.get("objective_score", np.nan)))
        ]
        success_values = [float(bool(item.get("success", False))) for item in rollout_results]
        objective_mean = None if not objective_scores else float(np.mean(objective_scores))
        success_rate = 0.0 if not success_values else float(np.mean(success_values))
        failure_reasons = paper.summarize_failure_reasons(rollout_results)
        details_path = run_dir / "baseline_results.json"
        paper.atomic_write_json(
            details_path,
            {
                "run_id": run_id,
                "objective_mean": objective_mean,
                "success_rate": success_rate,
                "failure_reasons": failure_reasons,
                "rollouts": rollout_results,
            },
        )
        append_summary_row(
            args.summary_log_path,
            {
                "run_id": run_id,
                "started_at": paper.now_string(),
                "num_evals": int(args.num_evals),
                "objective_mean": paper.format_objective(objective_mean),
                "success_rate": f"{success_rate:.3f}",
                "failure_reasons": failure_reasons,
                "details_path": str(details_path),
            },
        )
        paper.atomic_write_json(
            args.state_path,
            {
                "updated_at": paper.now_string(),
                "status": "stopped",
                "run_id": run_id,
                "objective_mean": objective_mean,
                "success_rate": success_rate,
                "failure_reasons": failure_reasons,
                "details_path": str(details_path),
            },
        )
        print(
            f"baseline done | J={paper.format_objective(objective_mean)} | "
            f"success_rate={success_rate:.3f} | failures={failure_reasons or 'none'}"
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
