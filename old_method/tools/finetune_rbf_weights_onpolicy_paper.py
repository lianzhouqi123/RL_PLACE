import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from old_method.tools.rbf_weight_fitting_common import (
    add_shared_io_args,
    build_rbf_feature_matrix,
    build_matrix,
    build_output_payload,
    clip_weight_update,
    compute_psi_matrix,
    DAMPING_PARAMETER_NAMES,
    DXD_PARAMETER_NAMES,
    ensure_rbf_arrays,
    get_apply_to_control_mask,
    get_contact_mask,
    group_rows_by_run,
    infer_parameter_interface_name,
    load_csv_rows,
    load_rbf_payload,
    RBF_ALL_PARAMETER_NAMES,
    RBF_DXD_PARAMETER_NAMES,
    STIFFNESS_PARAMETER_NAMES,
    validate_parameter_interface,
)
from old_method.tools.fit_rbf_weights_supervised_paper import (
    _add_paper_label_args,
    _current_12d_feature_slice,
    _resolve_paper_label_config,
    build_paper_phi_star_and_lambda_weight,
    compute_per_output_fit_metrics,
    normalize_paper_safe_thresholds,
)

config = {
    "csv_path": Path("result/rbf_1/rbf_input_samples.csv"),  # 输入的 rollout CSV，由 demo 脚本导出。
    "rbf_config_path": Path("result/rbf_1/rbf_weight_init_supervised.json"),  # 没有 latest W 时使用的初始 RBF 配置。
    "output_path": Path("result/rbf_1/rbf_weight_onpolicy_next.json"),  # 输出下一版 W 配置的路径。
    "log_path": Path("result/rbf_1/finetune_rbf_weights_onpolicy.log"),  # 追加保存每次微调摘要日志的文本文件。
    "feature_prefix": "rbf_feature_z_raw",  # CSV 中用于重建 RBF 输入特征的列名前缀。
    "expected_parameter_interface": "match_input_config",  # 校验输入配置是 6 维、12 维或 18 维。
    "state_path": "result/rbf_1/rbf_weight_onpolicy_state.json",  # 默认读取上一轮写出的 state 文件，避免重复消费旧 run_id。
    "state_output_path": "result/rbf_1/rbf_weight_onpolicy_state.json",  # 本次运行结束后写出的 bookkeeping state 路径。

    "min_new_rows_to_update": 1,  # 至少需要多少条新的样本行，才允许开始一次更新。
    "min_new_contact_rows_to_update": 200,  # 至少需要多少条新的接触样本，才允许开始一次更新。
    "min_new_runs_to_update": 3,  # 至少需要多少个新的 run_id，才允许开始一次更新。

    "ridge_alpha": 0.5,  # 回归求解时的 L2 正则强度。
    "prior_alpha": 50.0,  # 约束新 W 不要偏离当前 W 太远的先验强度。
    "max_weight_step": None,  # 兼容旧参数：未分组设置时使用的全局权重限幅。
    "max_stiffness_weight_step": 0.5,  # k 参数每次外层更新中，单个权重元素允许变化的最大绝对值。
    "max_damping_weight_step": 1.0,  # d 参数每次外层更新中，单个权重元素允许变化的最大绝对值。
    "max_dxd_weight_step": 0.05,  # dxd 速度补偿参数每次外层更新中，单个权重元素允许变化的最大绝对值。

    "objective_dt": 0.010,  # 近似 rollout 目标函数积分时使用的采样周期。
    "objective_beta_ev": 1.0,  # 目标函数里 ||e_v|| 项的权重。
    "objective_beta_dev": 0.05,  # 目标函数里 ||de_v/dt|| 项的权重。
    "objective_alpha_force": 0.10,  # 目标函数里平移力范数项的权重。
    "objective_alpha_torque": 0.20,  # 目标函数里力矩范数项的权重。
    "objective_ev_smoothing_alpha": 0.25,  # 对 e_v 做 EMA 平滑后再差分求导的平滑系数。

    "require_apply_to_control": False,  # 为 True 时，只使用 apply_to_control=True 的 run。
    "normalize_basis": True,  # 是否将每一行 psi 归一化到和为 1。

    "label_source": "optimizer_teacher",  # 默认用离线优化器回放轨迹生成 delta K/D 目标；heuristic 仅作回退。
    "teacher_horizon_sec": 0.18,  # 离线回放窗口长度。当前 CSV 是按策略步记录，默认约 6 个 30ms 样本。
    "teacher_dt": 0.030,  # 离线优化器内部积分 dt；应与保存轨迹的行间采样周期一致。
    "teacher_objective_w": 0.4,
    "teacher_force_clip": [10.0] * 6,
    "teacher_k_min": [40.0] * 6,
    "teacher_k_max": [220.0] * 6,
    "teacher_d_min": [60.0] * 6,
    "teacher_d_max": [600.0] * 6,
    "teacher_md": [5.0] * 6,
    "teacher_damping_scale": 3.5,
    "teacher_error_weights": [1.0] * 6,
    "teacher_velocity_error_weights": [1.0] * 6,
    "teacher_delta_regularization": 5e-7,
    "teacher_delta_rate_regularization": 0.0,
    "teacher_target_scale": 0.5,
    "teacher_maxiter": 40,
    "teacher_ftol": 1e-7,
    "teacher_finite_diff_eps": 1e-3,  # 兼容旧命名；当前纯 NumPy 教师用作最小初始坐标搜索步长。
    "teacher_accept_failed_improvement": True,

    "k_kf": [4.0] * 6,
    "k_kv": [2.0] * 6,
    "k_df": [8.0] * 6,
    "k_dv": [12.0] * 6,
    "k_dxdf": [0.06, 0.06, 0.03, 0.6, 0.6, 0.6],
    "k_dxdv": [0.06, 0.06, 0.03, 0.6, 0.6, 0.6],
    "f_safe": [10, 10, 8, 3, 3, 3],  # 原始力/力矩死区阈值；使用时按 feature_scales[:6] 归一化。
    "e_safe": [0.02, 0.02, 0.02, 0.01, 0.01, 0.01],  # 原始速度误差死区阈值；使用时按 feature_scales[6:12] 归一化。
    "k_rho_f": [3.0] * 6,
    "k_rho_v": [1.5] * 6,
    "delta_K_max": [2.0] * 6,
    "delta_D_max": [5.0] * 6,
    "delta_dxd_max": [0.10, 0.10, 0.05, 0.10, 0.10, 0.10],
    "rho_max": [3.0] * 6,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Incrementally fine-tune RBF weights from on-policy real-robot rollouts. "
            "The script reads the current config, scores new run_id groups from the CSV, "
            "and solves a prior-regularized ridge update for the next W."
        )
    )
    add_shared_io_args(
        parser,
        default_output_path=config["output_path"],
        default_csv_path=config["csv_path"],
        default_rbf_config_path=config["rbf_config_path"],
        default_feature_prefix=config["feature_prefix"],
    )
    _add_paper_label_args(parser)
    parser.add_argument(
        "--expected-parameter-interface",
        type=str,
        default=config["expected_parameter_interface"],
        choices=["match_input_config", "core_6d", "full_12d", "full_18d"],
        help=(
            "Validate the input RBF config against a named parameter interface. "
            "`match_input_config` accepts 6D, 12D or 18D parameter outputs."
        ),
    )
    parser.add_argument(
        "--state-path",
        type=Path,
        default=config["state_path"],
        help=(
            "Optional state JSON created by a previous invocation. "
            "When provided, only unseen run_id values will be consumed."
        ),
    )
    parser.add_argument(
        "--state-output-path",
        type=str,
        default=config["state_output_path"],
        help="Where to write the updated state JSON.",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=config["log_path"],
        help="Append each finetune summary to this text log file.",
    )
    parser.add_argument(
        "--min-new-rows-to-update",
        type=int,
        default=config["min_new_rows_to_update"],
        help="Minimum number of new rows required before an update is allowed.",
    )
    parser.add_argument(
        "--min-new-contact-rows-to-update",
        type=int,
        default=config["min_new_contact_rows_to_update"],
        help="Minimum number of new contact rows required before an update is allowed.",
    )
    parser.add_argument(
        "--min-new-runs-to-update",
        type=int,
        default=config["min_new_runs_to_update"],
        help="Minimum number of new run_id groups required before an update is allowed.",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=config["ridge_alpha"],
        help="L2 regularization used by the new weighted ridge fit.",
    )
    parser.add_argument(
        "--prior-alpha",
        type=float,
        default=config["prior_alpha"],
        help="How strongly the update should stay close to the current W.",
    )
    parser.add_argument(
        "--max-weight-step",
        type=float,
        default=config["max_weight_step"],
        help=(
            "Legacy global absolute per-entry cap applied to one fine-tune update step. "
            "Used only for parameters whose group-specific cap is None."
        ),
    )
    parser.add_argument(
        "--max-stiffness-weight-step",
        type=float,
        default=config["max_stiffness_weight_step"],
        help="Absolute per-entry cap for stiffness parameter weights kx/ky/kz/krx/kry/krz.",
    )
    parser.add_argument(
        "--max-damping-weight-step",
        type=float,
        default=config["max_damping_weight_step"],
        help="Absolute per-entry cap for damping parameter weights dx/dy/dz/drx/dry/drz.",
    )
    parser.add_argument(
        "--max-dxd-weight-step",
        type=float,
        default=config["max_dxd_weight_step"],
        help="Absolute per-entry cap for dxd velocity residual weights dxd_x/.../dxd_rz.",
    )
    parser.add_argument(
        "--objective-dt",
        type=float,
        default=config["objective_dt"],
        help="Sampling period used by the discrete rollout objective integral.",
    )
    parser.add_argument(
        "--objective-beta-ev",
        type=float,
        default=config["objective_beta_ev"],
        help="Weight for the velocity tracking error term ||e_v||.",
    )
    parser.add_argument(
        "--objective-beta-dev",
        type=float,
        default=config["objective_beta_dev"],
        help="Weight for the velocity-error derivative term ||de_v/dt||.",
    )
    parser.add_argument(
        "--objective-alpha-force",
        type=float,
        default=config["objective_alpha_force"],
        help="Weight for the translational force norm term.",
    )
    parser.add_argument(
        "--objective-alpha-torque",
        type=float,
        default=config["objective_alpha_torque"],
        help="Weight for the torque norm term.",
    )
    parser.add_argument(
        "--objective-ev-smoothing-alpha",
        type=float,
        default=config["objective_ev_smoothing_alpha"],
        help=(
            "EMA smoothing factor applied to e_v before computing its discrete derivative. "
            "Use 0 to disable filtering."
        ),
    )
    parser.add_argument(
        "--require-apply-to-control",
        action="store_true",
        default=bool(config["require_apply_to_control"]),
        help="Only use runs whose CSV rows were collected with apply_to_control=True.",
    )
    parser.add_argument(
        "--allow-shadow-runs",
        action="store_false",
        dest="require_apply_to_control",
        help="Allow run_id groups that were logged with apply_to_control=False.",
    )
    parser.add_argument(
        "--normalize-basis",
        action="store_true",
        default=bool(config["normalize_basis"]),
        help="Normalize RBF activations so each psi row sums to one.",
    )
    parser.add_argument(
        "--no-normalize-basis",
        action="store_false",
        dest="normalize_basis",
        help="Disable basis normalization when reconstructing psi.",
    )
    parser.add_argument(
        "--label-source",
        type=str,
        default=config["label_source"],
        choices=["optimizer_teacher", "heuristic"],
        help=(
            "How to generate RBF residual targets. `optimizer_teacher` replays saved "
            "trajectory rows offline and solves the local admittance optimizer for "
            "delta K/D labels; `heuristic` keeps the old hand-designed direction."
        ),
    )
    parser.add_argument(
        "--teacher-horizon-sec",
        type=float,
        default=config["teacher_horizon_sec"],
        help="Offline optimizer replay horizon in seconds.",
    )
    parser.add_argument(
        "--teacher-dt",
        type=float,
        default=config["teacher_dt"],
        help="Offline optimizer integration dt. Match this to the saved CSV row period.",
    )
    parser.add_argument(
        "--teacher-objective-w",
        type=float,
        default=config["teacher_objective_w"],
        help="Offline optimizer objective blend weight.",
    )
    parser.add_argument(
        "--teacher-force-clip",
        nargs="+",
        type=float,
        default=config["teacher_force_clip"],
        help="Per-axis wrench clip used by the offline optimizer replay.",
    )
    parser.add_argument(
        "--teacher-k-min",
        nargs="+",
        type=float,
        default=config["teacher_k_min"],
        help="Per-axis minimum applied stiffness in the offline optimizer.",
    )
    parser.add_argument(
        "--teacher-k-max",
        nargs="+",
        type=float,
        default=config["teacher_k_max"],
        help="Per-axis maximum applied stiffness in the offline optimizer.",
    )
    parser.add_argument(
        "--teacher-d-min",
        nargs="+",
        type=float,
        default=config["teacher_d_min"],
        help="Per-axis minimum applied damping in the offline optimizer.",
    )
    parser.add_argument(
        "--teacher-d-max",
        nargs="+",
        type=float,
        default=config["teacher_d_max"],
        help="Per-axis maximum applied damping in the offline optimizer.",
    )
    parser.add_argument(
        "--teacher-md",
        nargs="+",
        type=float,
        default=config["teacher_md"],
        help="Per-axis admittance mass used by the offline optimizer.",
    )
    parser.add_argument(
        "--teacher-damping-scale",
        type=float,
        default=config["teacher_damping_scale"],
        help="Fallback nominal damping scale: D = scale * sqrt(M * K).",
    )
    parser.add_argument(
        "--teacher-error-weights",
        nargs="+",
        type=float,
        default=config["teacher_error_weights"],
        help="Per-axis position/orientation error weights for the offline optimizer.",
    )
    parser.add_argument(
        "--teacher-velocity-error-weights",
        nargs="+",
        type=float,
        default=config["teacher_velocity_error_weights"],
        help="Per-axis velocity-error weights for the offline optimizer.",
    )
    parser.add_argument(
        "--teacher-delta-regularization",
        type=float,
        default=config["teacher_delta_regularization"],
        help="L2 regularization on the optimized delta K/D labels.",
    )
    parser.add_argument(
        "--teacher-delta-rate-regularization",
        type=float,
        default=config["teacher_delta_rate_regularization"],
        help="Regularization against the optimizer's previous delta. Default 0 for independent offline labels.",
    )
    parser.add_argument(
        "--teacher-target-scale",
        type=float,
        default=config["teacher_target_scale"],
        help="Scale applied to optimizer-teacher delta K/D/dxd labels before ridge fitting.",
    )
    parser.add_argument(
        "--teacher-maxiter",
        type=int,
        default=config["teacher_maxiter"],
        help="Maximum coordinate-search sweeps for each offline teacher solve.",
    )
    parser.add_argument(
        "--teacher-ftol",
        type=float,
        default=config["teacher_ftol"],
        help="Minimum objective/step tolerance for each offline teacher solve.",
    )
    parser.add_argument(
        "--teacher-finite-diff-eps",
        type=float,
        default=config["teacher_finite_diff_eps"],
        help="Minimum initial coordinate-search step used by each offline teacher solve.",
    )
    parser.add_argument(
        "--teacher-accept-failed-improvement",
        action="store_true",
        default=bool(config["teacher_accept_failed_improvement"]),
        help="Compatibility flag; the current NumPy teacher accepts only objective-improving deltas.",
    )
    parser.add_argument(
        "--teacher-reject-failed-improvement",
        action="store_false",
        dest="teacher_accept_failed_improvement",
        help="Compatibility flag for older optimizer-teacher experiments.",
    )
    return parser.parse_args()


def load_previous_state(file_obj):
    if file_obj is None:
        return {
            "processed_run_ids": [],
            "history": [],
            "iteration": 0,
        }
    if isinstance(file_obj, (str, Path)):
        state_path = Path(file_obj)
        if not state_path.exists():
            return {
                "processed_run_ids": [],
                "history": [],
                "iteration": 0,
            }
        with state_path.open("r", encoding="utf-8") as file_obj_handle:
            state = json.load(file_obj_handle)
    else:
        with file_obj:
            state = json.load(file_obj)
    if not isinstance(state, dict):
        raise ValueError("State JSON must contain an object payload.")
    state.setdefault("processed_run_ids", [])
    state.setdefault("history", [])
    state.setdefault("iteration", 0)
    return state


def _cli_arg_was_provided(option_name: str) -> bool:
    return any(
        arg == option_name or arg.startswith(f"{option_name}=")
        for arg in sys.argv[1:]
    )


def resolve_rbf_config_path(args, state: dict, *, explicit_rbf_config_path: bool):
    configured_path = Path(args.rbf_config_path)
    if explicit_rbf_config_path:
        return configured_path, "explicit_cli"

    candidates = []
    last_output_config = state.get("last_output_config")
    if last_output_config:
        candidates.append((Path(last_output_config), "state_last_output_config"))

    output_path = Path(args.output_path)
    if output_path != configured_path:
        candidates.append((output_path, "existing_output_path"))

    for candidate_path, source in candidates:
        if candidate_path.exists():
            return candidate_path, source

    return configured_path, "default_initial_config"


def _extract_vector_series(rows, prefix: str, size: int) -> np.ndarray:
    return np.asarray(
        [
            [float(row.get(f"{prefix}_{idx}", 0.0)) for idx in range(size)]
            for row in rows
        ],
        dtype=np.float64,
    )


def _ema_filter(series: np.ndarray, alpha: float) -> np.ndarray:
    series = np.asarray(series, dtype=np.float64)
    if series.ndim != 2:
        raise ValueError("`series` must be a 2-D array.")
    alpha = float(alpha)
    if alpha <= 0.0:
        return series.copy()
    if alpha > 1.0:
        raise ValueError("`objective_ev_smoothing_alpha` must be within [0, 1].")

    filtered = np.empty_like(series)
    filtered[0] = series[0]
    for idx in range(1, series.shape[0]):
        filtered[idx] = alpha * series[idx] + (1.0 - alpha) * filtered[idx - 1]
    return filtered


def compute_rollout_objective_metrics(
    rows: list[dict],
    *,
    dt: float,
    beta_ev: float,
    beta_dev: float,
    alpha_force: float,
    alpha_torque: float,
    ev_smoothing_alpha: float,
) -> dict:
    if dt <= 0.0:
        raise ValueError("`objective_dt` must be positive.")

    velocity_error_local = _extract_vector_series(rows, "rbf_velocity_error_local", 6)
    # CSV stores desired - actual, while the user-defined e_v is actual - cmd.
    # Norm-based terms are sign-invariant, so we can reuse the recorded vector directly.
    ev_filtered = _ema_filter(velocity_error_local, ev_smoothing_alpha)
    dev = np.zeros_like(ev_filtered)
    if ev_filtered.shape[0] >= 2:
        dev[1:] = (ev_filtered[1:] - ev_filtered[:-1]) / float(dt)

    wrench_local = _extract_vector_series(rows, "rbf_wrench_local", 6)
    force_norm = np.linalg.norm(wrench_local[:, :3], axis=1)
    torque_norm = np.linalg.norm(wrench_local[:, 3:], axis=1)
    ev_norm = np.linalg.norm(ev_filtered, axis=1)
    dev_norm = np.linalg.norm(dev, axis=1)

    term_ev = float(beta_ev) * ev_norm
    term_dev = float(beta_dev) * dev_norm
    term_force = float(alpha_force) * force_norm
    term_torque = float(alpha_torque) * torque_norm
    objective_integrand = term_ev + term_dev + term_force + term_torque

    return {
        "num_steps": int(len(rows)),
        "objective_score": float(np.sum(objective_integrand) * dt),
        "objective_integral_ev": float(np.sum(term_ev) * dt),
        "objective_integral_dev": float(np.sum(term_dev) * dt),
        "objective_integral_force": float(np.sum(term_force) * dt),
        "objective_integral_torque": float(np.sum(term_torque) * dt),
        "mean_ev_norm": float(np.mean(ev_norm)) if ev_norm.size else 0.0,
        "mean_dev_norm": float(np.mean(dev_norm)) if dev_norm.size else 0.0,
        "mean_force_norm": float(np.mean(force_norm)) if force_norm.size else 0.0,
        "mean_torque_norm": float(np.mean(torque_norm)) if torque_norm.size else 0.0,
        "peak_ev_norm": float(np.max(ev_norm)) if ev_norm.size else 0.0,
        "peak_dev_norm": float(np.max(dev_norm)) if dev_norm.size else 0.0,
        "peak_force_norm": float(np.max(force_norm)) if force_norm.size else 0.0,
        "peak_torque_norm": float(np.max(torque_norm)) if torque_norm.size else 0.0,
        "contact_ratio": float(
            np.mean([int(row.get("rbf_contact_active", 0)) != 0 for row in rows])
        ) if rows else 0.0,
    }


def append_finetune_log(
    *,
    log_path: Path,
    args,
    candidate_run_ids,
    candidate_rows,
    contact_mask,
    objective_scores: np.ndarray,
    sorted_run_scores,
    update_metrics: dict,
    inner_update_history,
):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    num_new_rows = int(len(candidate_rows))
    num_new_contact_rows = int(np.sum(np.asarray(contact_mask, dtype=bool)))
    lines = [
        "=" * 80,
        f"timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"csv_path: {args.csv_path}",
        f"rbf_config_path: {args.rbf_config_path}",
        f"rbf_config_source: {getattr(args, 'rbf_config_source', 'unknown')}",
        f"output_path: {args.output_path}",
        f"state_output_path: {args.state_output_path}",
        f"weight_update_mode: {args.weight_update_mode}",
        f"label_source: {getattr(args, 'label_source', 'unknown')}",
        (
            "thresholds: "
            f"min_new_rows={args.min_new_rows_to_update}, "
            f"min_new_contact_rows={args.min_new_contact_rows_to_update}, "
            f"min_new_runs={args.min_new_runs_to_update}"
        ),
        (
            "new_data: "
            f"num_runs={len(candidate_run_ids)}, "
            f"num_rows={num_new_rows}, "
            f"num_contact_rows={num_new_contact_rows}"
        ),
        (
            "objective_score_summary: "
            f"mean={float(np.mean(objective_scores)):.6f}, "
            f"min={float(np.min(objective_scores)):.6f}, "
            f"max={float(np.max(objective_scores)):.6f}"
        ),
        (
            "update_metrics: "
            f"delta_weight_l2_norm={update_metrics['delta_weight_l2_norm']:.6f}, "
            f"max_abs_weight_step={update_metrics['max_abs_weight_step']:.6f}, "
            f"max_abs_K_step={update_metrics['max_abs_stiffness_weight_step']:.6f}, "
            f"max_abs_D_step={update_metrics['max_abs_damping_weight_step']:.6f}, "
            f"max_abs_dxd_step={update_metrics['max_abs_dxd_weight_step']:.6f}, "
            f"num_inner_updates={update_metrics['num_inner_updates']}"
        ),
        "objective_score_per_run:",
    ]
    lines.extend(
        [f"  {run_id}: {float(score):.6f}" for run_id, score in sorted_run_scores]
    )
    lines.append("inner_update_history:")
    lines.extend(
        [
            "  "
            f"step={item['inner_step_idx']}/{update_metrics['num_inner_updates']}, "
            f"delta_w_l2={item['delta_weight_l2_norm']:.6f}, "
            f"max_abs_step={item['max_abs_weight_step']:.6f}"
            for item in inner_update_history
        ]
    )
    lines.append("")
    with log_path.open("a", encoding="utf-8") as file_obj:
        file_obj.write("\n".join(lines))


def append_finetune_skip_log(*, log_path: Path, args, reason: str) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=" * 80,
        f"timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "status: skipped",
        f"reason: {reason}",
        f"csv_path: {args.csv_path}",
        f"rbf_config_path: {args.rbf_config_path}",
        f"rbf_config_source: {getattr(args, 'rbf_config_source', 'unknown')}",
        f"state_path: {args.state_path}",
        "",
    ]
    with log_path.open("a", encoding="utf-8") as file_obj:
        file_obj.write("\n".join(lines))


def validate_update_data_volume(
    *,
    candidate_run_ids,
    candidate_rows,
    contact_mask,
    min_new_rows_to_update: int,
    min_new_contact_rows_to_update: int,
    min_new_runs_to_update: int,
) -> None:
    num_new_runs = int(len(candidate_run_ids))
    num_new_rows = int(len(candidate_rows))
    num_new_contact_rows = int(np.sum(np.asarray(contact_mask, dtype=bool)))

    failures = []
    if num_new_runs < int(min_new_runs_to_update):
        failures.append(
            f"new run_id groups {num_new_runs} < required {int(min_new_runs_to_update)}"
        )
    if num_new_rows < int(min_new_rows_to_update):
        failures.append(
            f"new rows {num_new_rows} < required {int(min_new_rows_to_update)}"
        )
    if num_new_contact_rows < int(min_new_contact_rows_to_update):
        failures.append(
            "new contact rows "
            f"{num_new_contact_rows} < required {int(min_new_contact_rows_to_update)}"
        )

    if failures:
        raise ValueError(
            "Skip finetune update because the newly collected data volume is below the configured threshold: "
            + "; ".join(failures)
        )


def _resolve_optional_positive_float(value, *, name: str):
    if value is None:
        return None
    value = float(value)
    if value <= 0.0:
        raise ValueError(f"`{name}` must be positive when provided.")
    return value


def build_max_weight_step_vector(parameter_names: list[str], args) -> tuple[np.ndarray | None, dict]:
    global_step = _resolve_optional_positive_float(
        args.max_weight_step,
        name="max_weight_step",
    )
    stiffness_step = _resolve_optional_positive_float(
        args.max_stiffness_weight_step,
        name="max_stiffness_weight_step",
    )
    damping_step = _resolve_optional_positive_float(
        args.max_damping_weight_step,
        name="max_damping_weight_step",
    )
    dxd_step = _resolve_optional_positive_float(
        args.max_dxd_weight_step,
        name="max_dxd_weight_step",
    )

    cap_values = []
    for parameter_name in parameter_names:
        if parameter_name in STIFFNESS_PARAMETER_NAMES:
            cap = stiffness_step if stiffness_step is not None else global_step
        elif parameter_name in DAMPING_PARAMETER_NAMES:
            cap = damping_step if damping_step is not None else global_step
        elif parameter_name in DXD_PARAMETER_NAMES:
            cap = dxd_step if dxd_step is not None else global_step
        else:
            cap = global_step
        cap_values.append(np.inf if cap is None else float(cap))

    cap_vector = np.asarray(cap_values, dtype=np.float64)
    if np.all(np.isinf(cap_vector)):
        resolved_vector = None
    else:
        resolved_vector = cap_vector

    return resolved_vector, {
        "global": global_step,
        "stiffness": stiffness_step,
        "damping": damping_step,
        "dxd": dxd_step,
        "per_parameter": [
            None if np.isinf(value) else float(value)
            for value in cap_vector.tolist()
        ],
    }


def _six_vector(value, *, name: str, nonnegative: bool = False, positive: bool = False) -> np.ndarray:
    parsed = np.asarray(value, dtype=np.float64)
    if parsed.ndim == 0:
        parsed = np.full(6, float(parsed), dtype=np.float64)
    else:
        parsed = parsed.reshape(-1)
        if parsed.size != 6:
            raise ValueError(f"`{name}` must be a scalar or length-6 vector, got {parsed.size}.")
    if np.any(~np.isfinite(parsed)):
        raise ValueError(f"`{name}` contains NaN or Inf.")
    if nonnegative and np.any(parsed < 0.0):
        raise ValueError(f"`{name}` must be non-negative.")
    if positive and np.any(parsed <= 0.0):
        raise ValueError(f"`{name}` must be positive.")
    return parsed.astype(np.float64, copy=True)


def _require_vector_matrix(rows: list[dict], prefix: str, size: int) -> np.ndarray:
    missing = []
    for row_idx, row in enumerate(rows):
        for axis_idx in range(size):
            column_name = f"{prefix}_{axis_idx}"
            value = row.get(column_name)
            if value is None or value == "":
                missing.append((row_idx, column_name))
                break
    if missing:
        preview = ", ".join(
            f"row[{row_idx}] missing {column_name}" for row_idx, column_name in missing[:5]
        )
        raise ValueError(
            f"CSV is missing required `{prefix}` vector columns for optimizer_teacher. "
            f"{preview}. Recollect trajectories with the updated CSV logger."
        )
    return build_matrix(rows, prefix, size)


def _nominal_d_from_k(k_matrix: np.ndarray, *, md: np.ndarray, damping_scale: float) -> np.ndarray:
    k_matrix = np.asarray(k_matrix, dtype=np.float64)
    md = np.asarray(md, dtype=np.float64).reshape(1, 6)
    return float(damping_scale) * np.sqrt(np.maximum(k_matrix, 1e-6) * np.maximum(md, 1e-6))


def _build_force_replay_sequence(force_matrix: np.ndarray, row_idx: int, horizon_steps: int) -> np.ndarray:
    force_matrix = np.asarray(force_matrix, dtype=np.float64)
    horizon_steps = max(1, int(horizon_steps))
    row_idx = int(row_idx)
    start = max(0, row_idx - horizon_steps + 1)
    replay = force_matrix[start : row_idx + 1].copy()
    if replay.shape[0] <= 0:
        replay = np.zeros((1, 6), dtype=np.float64)
    if replay.shape[0] < horizon_steps:
        pad = np.repeat(replay[:1], horizon_steps - replay.shape[0], axis=0)
        replay = np.concatenate([pad, replay], axis=0)
    return replay


def _build_optimizer_teacher_config(args) -> tuple[dict, dict]:
    horizon_sec = float(args.teacher_horizon_sec)
    dt = float(args.teacher_dt)
    if horizon_sec <= 0.0:
        raise ValueError("`teacher_horizon_sec` must be positive.")
    if dt <= 0.0:
        raise ValueError("`teacher_dt` must be positive.")
    teacher_config = {
        "horizon_sec": horizon_sec,
        "dt": dt,
        "horizon_steps": max(1, int(np.ceil(horizon_sec / dt))),
        "objective_w": float(args.teacher_objective_w),
        "force_clip": _six_vector(args.teacher_force_clip, name="teacher_force_clip", nonnegative=True),
        "delta_k_max": _six_vector(args.delta_K_max, name="delta_K_max", nonnegative=True),
        "delta_d_max": _six_vector(args.delta_D_max, name="delta_D_max", nonnegative=True),
        "delta_dxd_max": _six_vector(args.delta_dxd_max, name="delta_dxd_max", nonnegative=True),
        "k_min": _six_vector(args.teacher_k_min, name="teacher_k_min", positive=True),
        "k_max": _six_vector(args.teacher_k_max, name="teacher_k_max", positive=True),
        "d_min": _six_vector(args.teacher_d_min, name="teacher_d_min", positive=True),
        "d_max": _six_vector(args.teacher_d_max, name="teacher_d_max", positive=True),
        "error_weights": _six_vector(args.teacher_error_weights, name="teacher_error_weights", nonnegative=True),
        "velocity_error_weights": _six_vector(
            args.teacher_velocity_error_weights,
            name="teacher_velocity_error_weights",
            nonnegative=True,
        ),
        "delta_regularization": float(args.teacher_delta_regularization),
        "delta_rate_regularization": float(args.teacher_delta_rate_regularization),
        "maxiter": int(args.teacher_maxiter),
        "ftol": float(args.teacher_ftol),
        "initial_step_fraction": float(args.teacher_finite_diff_eps),
        "accept_failed_improvement": bool(args.teacher_accept_failed_improvement),
    }
    if not 0.0 <= teacher_config["objective_w"] <= 1.0:
        raise ValueError("`teacher_objective_w` must be within [0, 1].")
    if teacher_config["delta_regularization"] < 0.0:
        raise ValueError("`teacher_delta_regularization` must be non-negative.")
    if teacher_config["delta_rate_regularization"] < 0.0:
        raise ValueError("`teacher_delta_rate_regularization` must be non-negative.")
    if float(args.teacher_target_scale) < 0.0:
        raise ValueError("`teacher_target_scale` must be non-negative.")
    if teacher_config["maxiter"] <= 0:
        raise ValueError("`teacher_maxiter` must be positive.")
    if teacher_config["ftol"] <= 0.0:
        raise ValueError("`teacher_ftol` must be positive.")
    if teacher_config["initial_step_fraction"] <= 0.0:
        raise ValueError("`teacher_finite_diff_eps` must be positive.")
    if np.any(teacher_config["k_min"] > teacher_config["k_max"]):
        raise ValueError("`teacher_k_min` must be <= `teacher_k_max` elementwise.")
    if np.any(teacher_config["d_min"] > teacher_config["d_max"]):
        raise ValueError("`teacher_d_min` must be <= `teacher_d_max` elementwise.")
    md = _six_vector(args.teacher_md, name="teacher_md", positive=True)
    debug_config = dict(teacher_config)
    for key, value in list(debug_config.items()):
        if isinstance(value, np.ndarray):
            debug_config[key] = value.tolist()
    debug_config["md"] = md.tolist()
    debug_config["damping_scale"] = float(args.teacher_damping_scale)
    debug_config["target_scale"] = float(args.teacher_target_scale)
    debug_config["replay_source"] = "saved_csv_rows"
    return {"optimizer": teacher_config, "md": md}, debug_config


def _simulate_admittance_error_dynamics(
    *,
    error: np.ndarray,
    velocity_error: np.ndarray,
    dxd_correction: np.ndarray | None = None,
    md: np.ndarray,
    kd: np.ndarray,
    dd: np.ndarray,
    force_sequence: np.ndarray,
    dt: float,
    objective_w: float,
    error_weights: np.ndarray,
    velocity_error_weights: np.ndarray,
) -> float:
    error = np.asarray(error, dtype=np.float64).reshape(6).copy()
    velocity_error = np.asarray(velocity_error, dtype=np.float64).reshape(6).copy()
    md = np.maximum(np.asarray(md, dtype=np.float64).reshape(6), 1e-9)
    kd = np.maximum(np.asarray(kd, dtype=np.float64).reshape(6), 1e-9)
    dd = np.maximum(np.asarray(dd, dtype=np.float64).reshape(6), 1e-9)
    if dxd_correction is None:
        dxd_correction = np.zeros(6, dtype=np.float64)
    dxd_correction = np.asarray(dxd_correction, dtype=np.float64).reshape(6)
    force_sequence = np.asarray(force_sequence, dtype=np.float64).reshape(-1, 6)
    inv_md = 1.0 / md
    total_cost = 0.0
    for sample_idx, wrench in enumerate(force_sequence):
        corrected_velocity_error = velocity_error + dxd_correction
        acceleration = inv_md * (wrench - dd * corrected_velocity_error - kd * error)
        velocity_error = velocity_error + acceleration * float(dt)
        error = error + corrected_velocity_error * float(dt)
        t_weight = float(sample_idx + 1) * float(dt)
        error_norm = float(np.linalg.norm(error_weights * error))
        velocity_error_norm = float(
            np.linalg.norm(velocity_error_weights * corrected_velocity_error)
        )
        total_cost += (
            t_weight
            * (
                float(objective_w) * error_norm
                + (1.0 - float(objective_w)) * velocity_error_norm
            )
            * float(dt)
        )
    return float(total_cost)


def _teacher_delta_objective(
    delta: np.ndarray,
    *,
    nominal_k: np.ndarray,
    nominal_d: np.ndarray,
    md: np.ndarray,
    error: np.ndarray,
    velocity_error: np.ndarray,
    force_sequence: np.ndarray,
    teacher_config: dict,
) -> float:
    delta = np.asarray(delta, dtype=np.float64).reshape(-1)
    if delta.size not in (12, 18):
        raise ValueError(f"`delta` must have length 12 or 18, got {delta.size}.")
    kd = np.clip(nominal_k + delta[:6], teacher_config["k_min"], teacher_config["k_max"])
    dd = np.clip(nominal_d + delta[6:12], teacher_config["d_min"], teacher_config["d_max"])
    dxd = delta[12:18] if delta.size >= 18 else np.zeros(6, dtype=np.float64)
    rollout_cost = _simulate_admittance_error_dynamics(
        error=error,
        velocity_error=velocity_error,
        dxd_correction=dxd,
        md=md,
        kd=kd,
        dd=dd,
        force_sequence=force_sequence,
        dt=teacher_config["dt"],
        objective_w=teacher_config["objective_w"],
        error_weights=teacher_config["error_weights"],
        velocity_error_weights=teacher_config["velocity_error_weights"],
    )
    delta_cost = float(teacher_config["delta_regularization"]) * float(np.dot(delta, delta))
    return float(rollout_cost + delta_cost)


def _solve_teacher_delta(
    *,
    nominal_k: np.ndarray,
    nominal_d: np.ndarray,
    md: np.ndarray,
    error: np.ndarray,
    velocity_error: np.ndarray,
    force_sequence: np.ndarray,
    teacher_config: dict,
    optimize_dxd: bool = False,
) -> dict:
    nominal_k = np.asarray(nominal_k, dtype=np.float64).reshape(6)
    nominal_d = np.asarray(nominal_d, dtype=np.float64).reshape(6)
    lower_k = np.maximum(-teacher_config["delta_k_max"], teacher_config["k_min"] - nominal_k)
    upper_k = np.minimum(teacher_config["delta_k_max"], teacher_config["k_max"] - nominal_k)
    lower_d = np.maximum(-teacher_config["delta_d_max"], teacher_config["d_min"] - nominal_d)
    upper_d = np.minimum(teacher_config["delta_d_max"], teacher_config["d_max"] - nominal_d)
    lower_parts = [lower_k, lower_d]
    upper_parts = [upper_k, upper_d]
    if bool(optimize_dxd):
        delta_dxd_max = np.asarray(teacher_config["delta_dxd_max"], dtype=np.float64).reshape(6)
        lower_parts.append(-delta_dxd_max)
        upper_parts.append(delta_dxd_max)
    lower = np.concatenate(lower_parts, axis=0)
    upper = np.concatenate(upper_parts, axis=0)
    upper = np.maximum(upper, lower)
    delta = np.zeros(lower.size, dtype=np.float64)
    baseline_objective = _teacher_delta_objective(
        delta,
        nominal_k=nominal_k,
        nominal_d=nominal_d,
        md=md,
        error=error,
        velocity_error=velocity_error,
        force_sequence=force_sequence,
        teacher_config=teacher_config,
    )

    span = np.maximum(upper - lower, 0.0)
    step = np.maximum(
        0.25 * span,
        np.minimum(float(teacher_config["initial_step_fraction"]), np.maximum(span, 1.0)),
    )
    step = np.where(span > 1e-12, step, 0.0)
    best_objective = baseline_objective
    nfev = 1
    iterations = 0

    for iteration_idx in range(int(teacher_config["maxiter"])):
        iterations = iteration_idx + 1
        improved = False
        for axis_idx in range(delta.size):
            if step[axis_idx] <= 1e-12:
                continue
            for direction in (1.0, -1.0):
                candidate = delta.copy()
                candidate[axis_idx] = np.clip(
                    candidate[axis_idx] + direction * step[axis_idx],
                    lower[axis_idx],
                    upper[axis_idx],
                )
                if candidate[axis_idx] == delta[axis_idx]:
                    continue
                objective = _teacher_delta_objective(
                    candidate,
                    nominal_k=nominal_k,
                    nominal_d=nominal_d,
                    md=md,
                    error=error,
                    velocity_error=velocity_error,
                    force_sequence=force_sequence,
                    teacher_config=teacher_config,
                )
                nfev += 1
                if objective + float(teacher_config["ftol"]) < best_objective:
                    delta = candidate
                    best_objective = objective
                    improved = True
        if not improved:
            step *= 0.5
            if float(np.max(step)) <= float(teacher_config["ftol"]):
                break

    status = "optimized" if best_objective < baseline_objective else "fallback_zero_delta"
    if status == "fallback_zero_delta":
        delta = np.zeros(lower.size, dtype=np.float64)
        best_objective = baseline_objective
    return {
        "status": status,
        "objective": float(best_objective),
        "baseline_objective": float(baseline_objective),
        "delta_k": delta[:6].copy(),
        "delta_d": delta[6:12].copy(),
        "delta_dxd": delta[12:18].copy() if delta.size >= 18 else np.zeros(6, dtype=np.float64),
        "iterations": int(iterations),
        "nfev": int(nfev),
    }


def build_optimizer_teacher_phi_star_and_lambda_weight(
    *,
    candidate_rows: list[dict],
    fitting_rows: list[dict],
    parameter_names: list[str],
    args,
) -> tuple[np.ndarray, np.ndarray, dict]:
    unsupported_names = [
        name
        for name in parameter_names
        if (
            name not in STIFFNESS_PARAMETER_NAMES
            and name not in DAMPING_PARAMETER_NAMES
            and name not in DXD_PARAMETER_NAMES
        )
    ]
    if unsupported_names:
        raise ValueError(f"Unsupported parameter names for optimizer_teacher: {unsupported_names}")
    optimize_dxd = any(name in DXD_PARAMETER_NAMES for name in parameter_names)

    teacher_config, teacher_debug_config = _build_optimizer_teacher_config(args)
    optimizer_config = teacher_config["optimizer"]
    md = teacher_config["md"]
    horizon_steps = int(optimizer_config["horizon_steps"])

    rows_by_run = group_rows_by_run(candidate_rows)
    fitting_row_ids = {id(row): out_idx for out_idx, row in enumerate(fitting_rows)}
    target_by_name = {
        name: np.zeros(len(fitting_rows), dtype=np.float64)
        for name in parameter_names
    }
    lambda_weight = np.ones((len(fitting_rows), len(parameter_names)), dtype=np.float64)

    status_counts: dict[str, int] = {}
    objective_improvements = []
    iteration_counts = []
    nfev_counts = []
    force_sample_counts = []
    max_abs_delta_k = 0.0
    max_abs_delta_d = 0.0
    max_abs_delta_dxd = 0.0
    num_teacher_solves = 0

    for run_id, run_rows in rows_by_run.items():
        run_output_indices = [
            fitting_row_ids[id(row)]
            for row in run_rows
            if id(row) in fitting_row_ids
        ]
        if not run_output_indices:
            continue

        wrench_world = _require_vector_matrix(run_rows, "wrench_world", 6)
        state_error_w = _require_vector_matrix(run_rows, "controller_state_error_w", 6)
        twist_error_w = _require_vector_matrix(run_rows, "controller_twist_error_w", 6)
        k_target = _require_vector_matrix(run_rows, "k_target", 6)
        try:
            nominal_d = _require_vector_matrix(run_rows, "nominal_d", 6)
        except ValueError:
            nominal_d = _nominal_d_from_k(
                k_target,
                md=md,
                damping_scale=float(args.teacher_damping_scale),
            )

        for row_idx, row in enumerate(run_rows):
            output_idx = fitting_row_ids.get(id(row))
            if output_idx is None:
                continue
            force_sequence = _build_force_replay_sequence(
                wrench_world,
                row_idx,
                horizon_steps,
            )
            if optimizer_config["force_clip"] is not None:
                force_clip = np.asarray(optimizer_config["force_clip"], dtype=np.float64).reshape(1, 6)
                force_sequence = np.clip(force_sequence, -force_clip, force_clip)
            result = _solve_teacher_delta(
                nominal_k=k_target[row_idx],
                nominal_d=nominal_d[row_idx],
                md=md,
                error=state_error_w[row_idx],
                velocity_error=twist_error_w[row_idx],
                force_sequence=force_sequence,
                teacher_config=optimizer_config,
                optimize_dxd=optimize_dxd,
            )
            raw_delta_k = np.asarray(result["delta_k"], dtype=np.float64).reshape(6)
            raw_delta_d = np.asarray(result["delta_d"], dtype=np.float64).reshape(6)
            raw_delta_dxd = np.asarray(result["delta_dxd"], dtype=np.float64).reshape(6)
            target_scale = float(args.teacher_target_scale)
            target_delta_k = target_scale * raw_delta_k
            target_delta_d = target_scale * raw_delta_d
            target_delta_dxd = target_scale * raw_delta_dxd

            delta_by_name = {
                **{
                    name: float(target_delta_k[axis_idx])
                    for axis_idx, name in enumerate(RBF_ALL_PARAMETER_NAMES[:6])
                },
                **{
                    name: float(target_delta_d[axis_idx])
                    for axis_idx, name in enumerate(RBF_ALL_PARAMETER_NAMES[6:])
                },
                **{
                    name: float(target_delta_dxd[axis_idx])
                    for axis_idx, name in enumerate(RBF_DXD_PARAMETER_NAMES)
                },
            }
            for parameter_name in parameter_names:
                target_by_name[parameter_name][output_idx] = delta_by_name[parameter_name]

            status = str(result["status"])
            status_counts[status] = status_counts.get(status, 0) + 1
            objective_improvements.append(
                float(result["baseline_objective"] - result["objective"])
            )
            iteration_counts.append(int(result["iterations"]))
            nfev_counts.append(int(result["nfev"]))
            force_sample_counts.append(int(force_sequence.shape[0]))
            max_abs_delta_k = max(max_abs_delta_k, float(np.max(np.abs(target_delta_k))))
            max_abs_delta_d = max(max_abs_delta_d, float(np.max(np.abs(target_delta_d))))
            max_abs_delta_dxd = max(
                max_abs_delta_dxd,
                float(np.max(np.abs(target_delta_dxd))),
            )
            num_teacher_solves += 1

    phi_star = np.column_stack([target_by_name[name] for name in parameter_names])
    improvements = np.asarray(objective_improvements, dtype=np.float64)
    debug = {
        "label_source": "optimizer_teacher",
        "teacher_config": teacher_debug_config,
        "num_teacher_solves": int(num_teacher_solves),
        "status_counts": status_counts,
        "mean_objective_improvement": float(np.mean(improvements)) if improvements.size else 0.0,
        "min_objective_improvement": float(np.min(improvements)) if improvements.size else 0.0,
        "max_objective_improvement": float(np.max(improvements)) if improvements.size else 0.0,
        "mean_iterations": float(np.mean(iteration_counts)) if iteration_counts else 0.0,
        "mean_nfev": float(np.mean(nfev_counts)) if nfev_counts else 0.0,
        "mean_force_samples": float(np.mean(force_sample_counts)) if force_sample_counts else 0.0,
        "max_abs_delta_K_target": float(max_abs_delta_k),
        "max_abs_delta_D_target": float(max_abs_delta_d),
        "max_abs_delta_dxd_target": float(max_abs_delta_dxd),
        "mean_phi_star": np.mean(phi_star, axis=0).tolist() if phi_star.size else [],
        "max_abs_phi_star": np.max(np.abs(phi_star), axis=0).tolist() if phi_star.size else [],
    }
    return phi_star, lambda_weight, debug


def solve_per_output_prior_weighted_ridge(
    psi_matrix: np.ndarray,
    target_matrix: np.ndarray,
    lambda_weight: np.ndarray,
    *,
    ridge_alpha: float,
    prior_weights: np.ndarray,
    prior_alpha: float,
) -> np.ndarray:
    psi_matrix = np.asarray(psi_matrix, dtype=np.float64)
    target_matrix = np.asarray(target_matrix, dtype=np.float64)
    lambda_weight = np.asarray(lambda_weight, dtype=np.float64)
    prior_weights = np.asarray(prior_weights, dtype=np.float64)
    if psi_matrix.ndim != 2:
        raise ValueError("`psi_matrix` must be 2-D.")
    if target_matrix.ndim != 2 or lambda_weight.ndim != 2:
        raise ValueError("`target_matrix` and `lambda_weight` must be 2-D.")
    if target_matrix.shape != lambda_weight.shape:
        raise ValueError("`target_matrix` and `lambda_weight` shape mismatch.")
    if psi_matrix.shape[0] != target_matrix.shape[0]:
        raise ValueError("`psi_matrix` and `target_matrix` row count mismatch.")
    expected_prior_shape = (psi_matrix.shape[1], target_matrix.shape[1])
    if prior_weights.shape != expected_prior_shape:
        raise ValueError(
            f"`prior_weights` must have shape {expected_prior_shape}, got {prior_weights.shape}."
        )
    if np.any(lambda_weight < 0.0):
        raise ValueError("`lambda_weight` must be non-negative.")

    num_basis = psi_matrix.shape[1]
    output_dim = target_matrix.shape[1]
    identity = np.eye(num_basis, dtype=np.float64)
    candidate_weights = np.empty((num_basis, output_dim), dtype=np.float64)
    regularization = (float(ridge_alpha) + float(prior_alpha)) * identity
    for output_idx in range(output_dim):
        weight_col = lambda_weight[:, output_idx]
        weighted_psi = psi_matrix * weight_col[:, None]
        lhs = psi_matrix.T @ weighted_psi + regularization
        rhs = (
            psi_matrix.T @ (weight_col * target_matrix[:, output_idx])
            + float(prior_alpha) * prior_weights[:, output_idx]
        )
        candidate_weights[:, output_idx] = np.linalg.solve(lhs, rhs)
    return candidate_weights


def main():
    args = parse_args()
    args.weight_update_mode = "paper_per_output_prior_ridge"
    explicit_rbf_config_path = _cli_arg_was_provided("--rbf-config-path")
    rows = load_csv_rows(args.csv_path)
    state = load_previous_state(args.state_path)
    resolved_rbf_config_path, rbf_config_source = resolve_rbf_config_path(
        args,
        state,
        explicit_rbf_config_path=explicit_rbf_config_path,
    )
    args.rbf_config_path = resolved_rbf_config_path
    args.rbf_config_source = rbf_config_source

    print("Using config:")
    for key, value in config.items():
        print(f"  {key} = {value}")
    print("Resolved runtime args:")
    for key, value in vars(args).items():
        if key == "state_path":
            if value is None:
                display_value = None
            else:
                display_value = str(value)
        else:
            display_value = value
        print(f"  {key} = {display_value}")

    source_payload, raw_rbf_payload = load_rbf_payload(args.rbf_config_path)
    rbf_payload = ensure_rbf_arrays(raw_rbf_payload)

    grouped_rows = group_rows_by_run(rows)
    apply_to_control_mask = get_apply_to_control_mask(rows)
    row_apply_lookup = {
        id(row): bool(flag)
        for row, flag in zip(rows, apply_to_control_mask)
    }

    candidate_run_ids = []
    for run_id, run_rows in grouped_rows.items():
        if run_id in set(state.get("processed_run_ids", [])):
            continue
        if args.require_apply_to_control and not any(row_apply_lookup[id(row)] for row in run_rows):
            continue
        candidate_run_ids.append(run_id)

    if not candidate_run_ids:
        reason = (
            "No new run_id groups matched the current filters. "
            "If you just collected new on-policy data, check that apply_to_control=True "
            "and that the state file is not filtering them out."
        )
        append_finetune_skip_log(
            log_path=args.log_path,
            args=args,
            reason=reason,
        )
        raise ValueError(
            reason
        )
    if int(args.min_new_rows_to_update) <= 0:
        raise ValueError("`min_new_rows_to_update` must be positive.")
    if int(args.min_new_contact_rows_to_update) <= 0:
        raise ValueError("`min_new_contact_rows_to_update` must be positive.")
    if int(args.min_new_runs_to_update) <= 0:
        raise ValueError("`min_new_runs_to_update` must be positive.")

    candidate_rows = []
    candidate_run_metrics = {}
    for run_id in candidate_run_ids:
        run_rows = grouped_rows[run_id]
        metrics = compute_rollout_objective_metrics(
            run_rows,
            dt=args.objective_dt,
            beta_ev=args.objective_beta_ev,
            beta_dev=args.objective_beta_dev,
            alpha_force=args.objective_alpha_force,
            alpha_torque=args.objective_alpha_torque,
            ev_smoothing_alpha=args.objective_ev_smoothing_alpha,
        )
        metrics["score"] = metrics["objective_score"]
        candidate_run_metrics[run_id] = metrics
        candidate_rows.extend(run_rows)

    centers = rbf_payload["centers"]
    widths = rbf_payload["widths"]
    parameter_names = rbf_payload["parameter_names"]
    validate_parameter_interface(parameter_names, args.expected_parameter_interface)
    parameter_interface = infer_parameter_interface_name(parameter_names)
    current_weights = rbf_payload["weights"]
    feature_scales = np.asarray(
        rbf_payload.get("feature_scales", np.ones(centers.shape[1], dtype=np.float64)),
        dtype=np.float64,
    ).reshape(-1)
    contact_mask = get_contact_mask(candidate_rows)
    validate_update_data_volume(
        candidate_run_ids=candidate_run_ids,
        candidate_rows=candidate_rows,
        contact_mask=contact_mask,
        min_new_rows_to_update=args.min_new_rows_to_update,
        min_new_contact_rows_to_update=args.min_new_contact_rows_to_update,
        min_new_runs_to_update=args.min_new_runs_to_update,
    )

    fitting_rows = [
        row for row, is_contact in zip(candidate_rows, contact_mask) if bool(is_contact)
    ]
    if not fitting_rows:
        raise ValueError("No contact rows are available for paper on-policy fitting.")
    feature_matrix = build_rbf_feature_matrix(
        fitting_rows,
        feature_prefix=args.feature_prefix,
        feature_dim=centers.shape[1],
        feature_scales=feature_scales if args.feature_prefix.endswith("_raw") else None,
    )
    signed_force_matrix = build_matrix(fitting_rows, "rbf_wrench_local", 6)
    signed_velocity_error_matrix = build_matrix(
        fitting_rows,
        "rbf_velocity_error_local",
        6,
    )
    if args.feature_prefix.endswith("_raw"):
        active_feature_scales = _current_12d_feature_slice(
            feature_scales.reshape(1, -1)
        ).reshape(12)
        signed_force_matrix = signed_force_matrix / active_feature_scales[:6][None, :]
        signed_velocity_error_matrix = (
            signed_velocity_error_matrix / active_feature_scales[6:12][None, :]
        )
    psi_matrix = compute_psi_matrix(
        feature_matrix,
        centers,
        widths,
        normalize_basis=args.normalize_basis,
    )

    label_config_raw = _resolve_paper_label_config(args)
    if args.label_source == "optimizer_teacher":
        label_config = {}
        label_safe_threshold_debug = {}
        phi_star, lambda_weight, label_debug = (
            build_optimizer_teacher_phi_star_and_lambda_weight(
                candidate_rows=candidate_rows,
                fitting_rows=fitting_rows,
                parameter_names=parameter_names,
                args=args,
            )
        )
    elif args.label_source == "heuristic":
        label_config, label_safe_threshold_debug = normalize_paper_safe_thresholds(
            label_config_raw,
            feature_scales,
        )
        phi_star, lambda_weight, label_debug = build_paper_phi_star_and_lambda_weight(
            feature_matrix,
            label_config=label_config,
            parameter_names=parameter_names,
            signed_force_matrix=signed_force_matrix,
            signed_velocity_error_matrix=signed_velocity_error_matrix,
        )
    else:
        raise ValueError(f"Unsupported label_source: {args.label_source}")
    max_weight_step_vector, max_weight_step_config = build_max_weight_step_vector(
        parameter_names,
        args,
    )
    candidate_weights = solve_per_output_prior_weighted_ridge(
        psi_matrix,
        phi_star,
        lambda_weight,
        ridge_alpha=args.ridge_alpha,
        prior_weights=current_weights,
        prior_alpha=args.prior_alpha,
    )
    updated_weights = clip_weight_update(
        candidate_weights,
        current_weights,
        max_abs_step=max_weight_step_vector,
    )
    fit_metrics = compute_per_output_fit_metrics(
        psi_matrix,
        phi_star,
        updated_weights,
        lambda_weight,
    )
    max_weight_step_metadata = (
        None
        if max_weight_step_vector is None
        else [
            None if np.isinf(value) else float(value)
            for value in np.asarray(max_weight_step_vector, dtype=np.float64).tolist()
        ]
    )
    inner_update_history = [
        {
            "inner_step_idx": 1,
            "delta_weight_l2_norm": float(np.linalg.norm(updated_weights - current_weights)),
            "max_abs_weight_step": float(np.max(np.abs(updated_weights - current_weights))),
        }
    ]
    weight_delta = updated_weights - current_weights
    candidate_delta = candidate_weights - current_weights
    stiffness_mask = np.asarray(
        [name in STIFFNESS_PARAMETER_NAMES for name in parameter_names],
        dtype=bool,
    )
    damping_mask = np.asarray(
        [name in DAMPING_PARAMETER_NAMES for name in parameter_names],
        dtype=bool,
    )
    dxd_mask = np.asarray(
        [name in DXD_PARAMETER_NAMES for name in parameter_names],
        dtype=bool,
    )

    def _group_delta_metrics(delta_matrix: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
        if not np.any(mask):
            return 0.0, 0.0
        group_delta = np.asarray(delta_matrix, dtype=np.float64)[:, mask]
        return (
            float(np.linalg.norm(group_delta)),
            float(np.max(np.abs(group_delta))),
        )

    stiffness_delta_l2, stiffness_delta_max_abs = _group_delta_metrics(
        weight_delta,
        stiffness_mask,
    )
    damping_delta_l2, damping_delta_max_abs = _group_delta_metrics(
        weight_delta,
        damping_mask,
    )
    candidate_stiffness_delta_l2, candidate_stiffness_delta_max_abs = (
        _group_delta_metrics(candidate_delta, stiffness_mask)
    )
    candidate_damping_delta_l2, candidate_damping_delta_max_abs = (
        _group_delta_metrics(candidate_delta, damping_mask)
    )
    dxd_delta_l2, dxd_delta_max_abs = _group_delta_metrics(
        weight_delta,
        dxd_mask,
    )
    candidate_dxd_delta_l2, candidate_dxd_delta_max_abs = _group_delta_metrics(
        candidate_delta,
        dxd_mask,
    )
    update_metrics = {
        "current_weight_l2_norm": float(np.linalg.norm(current_weights)),
        "candidate_weight_l2_norm": float(np.linalg.norm(candidate_weights)),
        "updated_weight_l2_norm": float(np.linalg.norm(updated_weights)),
        "candidate_delta_weight_l2_norm": float(np.linalg.norm(candidate_delta)),
        "delta_weight_l2_norm": float(np.linalg.norm(weight_delta)),
        "candidate_max_abs_weight_step": float(np.max(np.abs(candidate_delta))),
        "max_abs_weight_step": float(np.max(np.abs(weight_delta))),
        "candidate_stiffness_delta_weight_l2_norm": candidate_stiffness_delta_l2,
        "candidate_damping_delta_weight_l2_norm": candidate_damping_delta_l2,
        "candidate_dxd_delta_weight_l2_norm": candidate_dxd_delta_l2,
        "candidate_max_abs_stiffness_weight_step": candidate_stiffness_delta_max_abs,
        "candidate_max_abs_damping_weight_step": candidate_damping_delta_max_abs,
        "candidate_max_abs_dxd_weight_step": candidate_dxd_delta_max_abs,
        "stiffness_delta_weight_l2_norm": stiffness_delta_l2,
        "damping_delta_weight_l2_norm": damping_delta_l2,
        "dxd_delta_weight_l2_norm": dxd_delta_l2,
        "max_abs_stiffness_weight_step": stiffness_delta_max_abs,
        "max_abs_damping_weight_step": damping_delta_max_abs,
        "max_abs_dxd_weight_step": dxd_delta_max_abs,
        "num_inner_updates": 1,
        "max_weight_step": max_weight_step_metadata,
        "num_fitting_rows": int(len(fitting_rows)),
        "phi_star_shape": list(phi_star.shape),
        "lambda_weight_shape": list(lambda_weight.shape),
    }

    run_summary = {
        run_id: dict(metrics)
        for run_id, metrics in candidate_run_metrics.items()
    }
    metadata_updates = {
        "generated_by": "tools/finetune_rbf_weights_onpolicy_paper.py",
        "paper_fit_version": "per_axis_targets_per_output_weights_prior_update",
        "source_csv": str(args.csv_path),
        "source_rbf_config": str(args.rbf_config_path),
        "source_rbf_config_resolution": getattr(args, "rbf_config_source", "unknown"),
        "num_rows_seen": int(len(candidate_rows)),
        "num_rows_used": int(len(fitting_rows)),
        "num_runs_used": int(len(candidate_run_ids)),
        "run_ids_used": list(candidate_run_ids),
        "min_new_rows_to_update": int(args.min_new_rows_to_update),
        "min_new_contact_rows_to_update": int(args.min_new_contact_rows_to_update),
        "min_new_runs_to_update": int(args.min_new_runs_to_update),
        "feature_prefix": args.feature_prefix,
        "feature_dim": int(centers.shape[1]),
        "num_basis": int(centers.shape[0]),
        "parameter_names": list(parameter_names),
        "parameter_interface": parameter_interface,
        "expected_parameter_interface": args.expected_parameter_interface,
        "weight_update_mode": "paper_per_output_prior_ridge",
        "label_source": str(args.label_source),
        "feature_scales": feature_scales.tolist(),
        "normalize_basis": bool(args.normalize_basis),
        "ridge_alpha": float(args.ridge_alpha),
        "prior_alpha": float(args.prior_alpha),
        "max_weight_step": None if args.max_weight_step is None else float(args.max_weight_step),
        "max_stiffness_weight_step": (
            None
            if args.max_stiffness_weight_step is None
            else float(args.max_stiffness_weight_step)
        ),
        "max_damping_weight_step": (
            None
            if args.max_damping_weight_step is None
            else float(args.max_damping_weight_step)
        ),
        "max_dxd_weight_step": (
            None
            if args.max_dxd_weight_step is None
            else float(args.max_dxd_weight_step)
        ),
        "max_weight_step_config": max_weight_step_config,
        "objective_config": {
            "dt": float(args.objective_dt),
            "beta_ev": float(args.objective_beta_ev),
            "beta_dev": float(args.objective_beta_dev),
            "alpha_force": float(args.objective_alpha_force),
            "alpha_torque": float(args.objective_alpha_torque),
            "ev_smoothing_alpha": float(args.objective_ev_smoothing_alpha),
        },
        "label_config": {
            key: np.asarray(value, dtype=np.float64).tolist()
            for key, value in label_config.items()
        },
        "label_config_raw": {
            key: np.asarray(value, dtype=np.float64).tolist()
            for key, value in label_config_raw.items()
        },
        "safe_threshold_normalization": label_safe_threshold_debug,
        "label_debug": label_debug,
        "phi_star_shape": list(phi_star.shape),
        "lambda_weight_shape": list(lambda_weight.shape),
        "fit_metrics": fit_metrics,
        "update_metrics": update_metrics,
        "inner_update_history": inner_update_history,
        "run_summary": run_summary,
    }
    output_payload = build_output_payload(
        source_payload=source_payload,
        source_rbf_payload=rbf_payload,
        updated_weights=updated_weights,
        metadata_updates=metadata_updates,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(output_payload, file_obj, indent=2)

    state_path = Path(args.state_output_path)
    next_state = dict(state)
    next_state["iteration"] = int(state.get("iteration", 0)) + 1
    next_state["processed_run_ids"] = sorted(
        set(state.get("processed_run_ids", [])) | set(candidate_run_ids)
    )
    history = list(state.get("history", []))
    history.append(
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "input_config": str(args.rbf_config_path),
            "output_config": str(args.output_path),
            "run_ids_used": list(candidate_run_ids),
            "fit_metrics": fit_metrics,
            "update_metrics": update_metrics,
            "inner_update_history": inner_update_history,
        }
    )
    next_state["history"] = history
    next_state["last_output_config"] = str(args.output_path)
    next_state["last_csv_path"] = str(args.csv_path)
    next_state["last_run_summary"] = run_summary

    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.open("w", encoding="utf-8") as file_obj:
        json.dump(next_state, file_obj, indent=2)

    objective_scores = np.asarray(
        [metrics["objective_score"] for metrics in candidate_run_metrics.values()],
        dtype=np.float64,
    )
    sorted_run_scores = sorted(
        (
            (run_id, metrics["objective_score"])
            for run_id, metrics in candidate_run_metrics.items()
        ),
        key=lambda item: item[1],
    )

    print(f"Wrote next on-policy W to {args.output_path}")
    print(f"Wrote updated state to {state_path}")
    print(f"num_new_runs: {len(candidate_run_ids)}")
    print("weight_update_mode: paper_per_output_prior_ridge")
    print(f"num_fitting_contact_rows: {len(fitting_rows)}")
    print(f"phi_star shape: {phi_star.shape}")
    print(f"lambda_weight shape: {lambda_weight.shape}")
    print(
        "objective_score summary: "
        f"mean={float(np.mean(objective_scores)):.6f}, "
        f"min={float(np.min(objective_scores)):.6f}, "
        f"max={float(np.max(objective_scores)):.6f}"
    )
    print("objective_score per run_id:")
    for run_id, score in sorted_run_scores:
        print(f"  {run_id}: {float(score):.6f}")
    print("inner update summary:")
    for item in inner_update_history:
        print(
            f"  step={item['inner_step_idx']}/1, "
            f"delta_w_l2={item['delta_weight_l2_norm']:.6f}, "
            f"max_abs_step={item['max_abs_weight_step']:.6f}"
        )
    print(f"delta_weight_l2_norm: {update_metrics['delta_weight_l2_norm']:.6f}")
    print(
        "max_abs_KD_dxd_weight_step: "
        f"K={update_metrics['max_abs_stiffness_weight_step']:.6f}, "
        f"D={update_metrics['max_abs_damping_weight_step']:.6f}, "
        f"dxd={update_metrics['max_abs_dxd_weight_step']:.6f}"
    )
    append_finetune_log(
        log_path=args.log_path,
        args=args,
        candidate_run_ids=candidate_run_ids,
        candidate_rows=candidate_rows,
        contact_mask=contact_mask,
        objective_scores=objective_scores,
        sorted_run_scores=sorted_run_scores,
        update_metrics=update_metrics,
        inner_update_history=inner_update_history,
    )
    print(f"Appended finetune log to {args.log_path}")


if __name__ == "__main__":
    main()
