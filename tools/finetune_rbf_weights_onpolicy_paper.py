import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from rbf_weight_fitting_common import (
    add_shared_io_args,
    build_rbf_feature_matrix,
    build_output_payload,
    clip_weight_update,
    compute_psi_matrix,
    DAMPING_PARAMETER_NAMES,
    ensure_rbf_arrays,
    get_apply_to_control_mask,
    get_contact_mask,
    group_rows_by_run,
    infer_parameter_interface_name,
    load_csv_rows,
    load_rbf_payload,
    STIFFNESS_PARAMETER_NAMES,
    validate_parameter_interface,
)
from fit_rbf_weights_supervised_paper import (
    _add_paper_label_args,
    _resolve_paper_label_config,
    build_paper_phi_star_and_lambda_weight,
    compute_per_output_fit_metrics,
)

config = {
    "csv_path": Path("result/rbf_1/rbf_input_samples.csv"),  # 输入的 rollout CSV，由 demo 脚本导出。
    "rbf_config_path": Path("result/rbf_1/rbf_weight_init_supervised.json"),  # 没有 latest W 时使用的初始 RBF 配置。
    "output_path": Path("result/rbf_1/rbf_weight_onpolicy_next.json"),  # 输出下一版 W 配置的路径。
    "log_path": Path("result/rbf_1/finetune_rbf_weights_onpolicy.log"),  # 追加保存每次微调摘要日志的文本文件。
    "feature_prefix": "rbf_feature_z_raw",  # CSV 中用于重建 RBF 输入特征的列名前缀。
    "expected_parameter_interface": "match_input_config",  # 校验输入配置是 6 维、12 维，或两者都接受。
    "state_path": "result/rbf_1/rbf_weight_onpolicy_state.json",  # 默认读取上一轮写出的 state 文件，避免重复消费旧 run_id。
    "state_output_path": "result/rbf_1/rbf_weight_onpolicy_state.json",  # 本次运行结束后写出的 bookkeeping state 路径。

    "min_new_rows_to_update": 1,  # 至少需要多少条新的样本行，才允许开始一次更新。
    "min_new_contact_rows_to_update": 200,  # 至少需要多少条新的接触样本，才允许开始一次更新。
    "min_new_runs_to_update": 3,  # 至少需要多少个新的 run_id，才允许开始一次更新。

    "ridge_alpha": 0.5,  # 回归求解时的 L2 正则强度。
    "prior_alpha": 8.0,  # 约束新 W 不要偏离当前 W 太远的先验强度。
    "max_weight_step": None,  # 兼容旧参数：未分组设置时使用的全局权重限幅。
    "max_stiffness_weight_step": 0.04,  # k 参数每次外层更新中，单个权重元素允许变化的最大绝对值。
    "max_damping_weight_step": 0.04,  # d 参数每次外层更新中，单个权重元素允许变化的最大绝对值。

    "objective_dt": 0.010,  # 近似 rollout 目标函数积分时使用的采样周期。
    "objective_beta_ev": 1.0,  # 目标函数里 ||e_v|| 项的权重。
    "objective_beta_dev": 0.05,  # 目标函数里 ||de_v/dt|| 项的权重。
    "objective_alpha_force": 0.10,  # 目标函数里平移力范数项的权重。
    "objective_alpha_torque": 0.20,  # 目标函数里力矩范数项的权重。
    "objective_ev_smoothing_alpha": 0.25,  # 对 e_v 做 EMA 平滑后再差分求导的平滑系数。

    "require_apply_to_control": False,  # 为 True 时，只使用 apply_to_control=True 的 run。
    "normalize_basis": True,  # 是否将每一行 psi 归一化到和为 1。

    "k_kf": [4.0] * 6,
    "k_kv": [2.0] * 6,
    "k_df": [8.0] * 6,
    "k_dv": [12.0] * 6,
    "k_rho_f": [3.0] * 6,
    "k_rho_v": [1.5] * 6,
    "delta_K_max": [10.0] * 6,
    "delta_D_max": [30.0] * 6,
    "rho_max": [5.0] * 6,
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
        choices=["match_input_config", "core_6d", "full_12d"],
        help=(
            "Validate the input RBF config against a named parameter interface. "
            "`match_input_config` accepts either 6D or 12D parameter outputs."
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

    cap_values = []
    for parameter_name in parameter_names:
        if parameter_name in STIFFNESS_PARAMETER_NAMES:
            cap = stiffness_step if stiffness_step is not None else global_step
        elif parameter_name in DAMPING_PARAMETER_NAMES:
            cap = damping_step if damping_step is not None else global_step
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
        "per_parameter": [
            None if np.isinf(value) else float(value)
            for value in cap_vector.tolist()
        ],
    }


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
    psi_matrix = compute_psi_matrix(
        feature_matrix,
        centers,
        widths,
        normalize_basis=args.normalize_basis,
    )

    label_config = _resolve_paper_label_config(args)
    phi_star, lambda_weight, label_debug = build_paper_phi_star_and_lambda_weight(
        feature_matrix,
        label_config=label_config,
        parameter_names=parameter_names,
    )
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
    update_metrics = {
        "current_weight_l2_norm": float(np.linalg.norm(current_weights)),
        "candidate_weight_l2_norm": float(np.linalg.norm(candidate_weights)),
        "updated_weight_l2_norm": float(np.linalg.norm(updated_weights)),
        "candidate_delta_weight_l2_norm": float(np.linalg.norm(candidate_delta)),
        "delta_weight_l2_norm": float(np.linalg.norm(weight_delta)),
        "candidate_max_abs_weight_step": float(np.max(np.abs(candidate_delta))),
        "max_abs_weight_step": float(np.max(np.abs(weight_delta))),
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
