import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from old_method.tools.rbf_weight_fitting_common import (
    add_gamma_arg,
    add_heuristic_args,
    add_shared_io_args,
    build_rbf_feature_matrix,
    build_heuristic_delta_targets,
    build_heuristic_label_config,
    build_matrix,
    build_output_payload,
    clip_weight_update,
    compute_fit_metrics,
    compute_psi_matrix,
    compute_run_badness,
    DAMPING_PARAMETER_NAMES,
    ensure_rbf_arrays,
    get_apply_to_control_mask,
    get_contact_mask,
    group_rows_by_run,
    infer_parameter_interface_name,
    load_csv_rows,
    load_rbf_payload,
    resolve_gamma,
    solve_weighted_ridge,
    STIFFNESS_PARAMETER_NAMES,
    validate_parameter_interface,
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

    "weight_update_mode": "low_rank_palpha",  # 权重更新模式：full_matrix 或 low_rank_palpha。

    "min_new_rows_to_update": 1,  # 至少需要多少条新的样本行，才允许开始一次更新。
    "min_new_contact_rows_to_update": 200,  # 至少需要多少条新的接触样本，才允许开始一次更新。
    "min_new_runs_to_update": 3,  # 至少需要多少个新的 run_id，才允许开始一次更新。

    "ridge_alpha": 0.5,  # 回归求解时的 L2 正则强度。
    "prior_alpha": 8.0,  # 约束新 W 不要偏离当前 W 太远的先验强度。
    "base_blend": 0.08,  # 至少将当前 phi 向 heuristic phi_target 拉近多少比例。
    "extra_blend": 0.2,  # 对表现更差的 run 额外增加多少 blend。
    "num_inner_updates": 3,  # 在同一批数据上做多少次更小步的 inner update。
    "sample_weight_run_gain": 0.7,  # 对差 run 中的样本额外加权多少。
    "run_badness_blend_gain": 0.7,  # 将 run badness 转成额外 blend 强度的系数。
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
    "low_rank_contact_top_k": 8,  # contact basis 组里保留平均激活最高的前 K 个 basis。

    "gamma": None,  # 可选的逐参数 gamma，用于把 delta_theta_target 换算成 phi_target。
    "stiffness_force_gain": 1.2,  # 启发式标签里：接触力越大，刚度下降越明显。
    "stiffness_velocity_gain": 0.6,  # 启发式标签里：力大且速度误差大时，额外增加刚度下降。
    "damping_contact_gain": 2.0,  # 启发式标签里：接触力越大，阻尼增加越明显。
    "damping_velocity_gain": 4.0,  # 启发式标签里：速度误差越大，阻尼增加越明显。
    "stiffness_delta_clip": 2.0,  # 启发式刚度 delta 目标的限幅大小。
    "damping_delta_clip": 8.0,  # 启发式阻尼 delta 目标的限幅大小。
    "sample_weight_contact_gain": 2.0,  # 对强接触样本额外增加多少回归权重。
    "sample_weight_velocity_gain": 1.0,  # 对速度误差大的样本额外增加多少回归权重。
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
    add_gamma_arg(parser, default_gamma=config["gamma"])
    add_heuristic_args(
        parser,
        default_stiffness_force_gain=config["stiffness_force_gain"],
        default_stiffness_velocity_gain=config["stiffness_velocity_gain"],
        default_damping_contact_gain=config["damping_contact_gain"],
        default_damping_velocity_gain=config["damping_velocity_gain"],
        default_stiffness_delta_clip=config["stiffness_delta_clip"],
        default_damping_delta_clip=config["damping_delta_clip"],
        default_sample_weight_contact_gain=config["sample_weight_contact_gain"],
        default_sample_weight_velocity_gain=config["sample_weight_velocity_gain"],
    )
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
        "--weight-update-mode",
        type=str,
        default=config["weight_update_mode"],
        choices=["full_matrix", "low_rank_palpha"],
        help="Weight update mode: full-matrix regression or low-rank P-alpha regression.",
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
        "--base-blend",
        type=float,
        default=config["base_blend"],
        help="Minimum blend ratio from current phi towards heuristic phi targets.",
    )
    parser.add_argument(
        "--extra-blend",
        type=float,
        default=config["extra_blend"],
        help="Additional blend ratio assigned to the worst runs in the current batch.",
    )
    parser.add_argument(
        "--num-inner-updates",
        type=int,
        default=config["num_inner_updates"],
        help=(
            "How many smaller inner updates to run on the same batch. "
            "Each inner step uses a fraction of the configured blend and max_weight_step."
        ),
    )
    parser.add_argument(
        "--sample-weight-run-gain",
        type=float,
        default=config["sample_weight_run_gain"],
        help="Extra sample weight assigned to poor-performing runs.",
    )
    parser.add_argument(
        "--run-badness-blend-gain",
        type=float,
        default=config["run_badness_blend_gain"],
        help="Multiplier that converts per-run badness into extra target blending.",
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
    parser.add_argument(
        "--low-rank-contact-top-k",
        type=int,
        default=config["low_rank_contact_top_k"],
        help="How many high-activation contact basis functions to keep in the contact group.",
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
    low_rank_directions,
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
    if low_rank_directions is not None:
        lines.append("low_rank_direction_summary:")
        lines.extend(
            [
                "  "
                f"{item['name']}: basis_group={item['basis_group']}, "
                f"output_group={item['output_group']}, "
                f"basis_count={len(item['basis_active_indices'])}, "
                f"outputs={item['output_member_names']}"
                for item in low_rank_directions
            ]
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


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        return vector.copy()
    return vector / norm


def _build_low_rank_output_groups(parameter_names: list[str]) -> list[dict]:
    parameter_names = list(parameter_names)
    group_specs = [
        ("translational_stiffness", {"kx", "ky", "kz"}),
        ("rotational_stiffness", {"krx", "kry", "krz"}),
        ("translational_damping", {"dx", "dy", "dz"}),
        ("rotational_damping", {"drx", "dry", "drz"}),
    ]

    groups = []
    for group_name, supported_names in group_specs:
        mask = np.asarray(
            [1.0 if name in supported_names else 0.0 for name in parameter_names],
            dtype=np.float64,
        )
        if float(np.sum(mask)) <= 0.0:
            continue
        groups.append(
            {
                "name": group_name,
                "mask": _normalize_vector(mask),
                "member_names": [
                    name for name in parameter_names if name in supported_names
                ],
            }
        )
    return groups


def _build_low_rank_basis_groups(
    psi_matrix: np.ndarray,
    *,
    contact_mask: np.ndarray,
    contact_top_k: int,
) -> list[dict]:
    psi_matrix = np.asarray(psi_matrix, dtype=np.float64)
    num_basis = int(psi_matrix.shape[1])
    groups = [
        {
            "name": "global_basis",
            "vector": _normalize_vector(np.ones(num_basis, dtype=np.float64)),
            "active_indices": list(range(num_basis)),
        }
    ]

    contact_mask = np.asarray(contact_mask, dtype=bool).reshape(-1)
    if np.any(contact_mask):
        contact_mean = np.mean(psi_matrix[contact_mask], axis=0)
    else:
        contact_mean = np.mean(psi_matrix, axis=0)
    top_k = max(1, min(int(contact_top_k), num_basis))
    top_indices = np.argsort(contact_mean)[::-1][:top_k]
    contact_vector = np.zeros(num_basis, dtype=np.float64)
    contact_vector[top_indices] = 1.0
    groups.append(
        {
            "name": "contact_basis",
            "vector": _normalize_vector(contact_vector),
            "active_indices": [int(idx) for idx in top_indices.tolist()],
        }
    )
    return groups


def build_low_rank_direction_matrices(
    psi_matrix: np.ndarray,
    *,
    parameter_names: list[str],
    contact_mask: np.ndarray,
    contact_top_k: int,
) -> tuple[list[dict], np.ndarray]:
    basis_groups = _build_low_rank_basis_groups(
        psi_matrix,
        contact_mask=contact_mask,
        contact_top_k=contact_top_k,
    )
    output_groups = _build_low_rank_output_groups(parameter_names)

    directions = []
    direction_matrices = []
    for basis_group in basis_groups:
        for output_group in output_groups:
            matrix = np.outer(basis_group["vector"], output_group["mask"])
            fro_norm = float(np.linalg.norm(matrix))
            if fro_norm <= 1e-12:
                continue
            matrix = matrix / fro_norm
            directions.append(
                {
                    "name": f"{basis_group['name']}__{output_group['name']}",
                    "basis_group": basis_group["name"],
                    "output_group": output_group["name"],
                    "basis_active_indices": list(basis_group["active_indices"]),
                    "output_member_names": list(output_group["member_names"]),
                    "fro_norm_before_normalization": fro_norm,
                }
            )
            direction_matrices.append(matrix)

    if not direction_matrices:
        raise ValueError("No low-rank direction matrices were constructed.")
    return directions, np.stack(direction_matrices, axis=0)


def solve_weighted_low_rank_delta(
    psi_matrix: np.ndarray,
    *,
    current_phi: np.ndarray,
    target_phi: np.ndarray,
    direction_matrices: np.ndarray,
    sample_weights: np.ndarray | None,
    ridge_alpha: float,
    prior_alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    psi_matrix = np.asarray(psi_matrix, dtype=np.float64)
    current_phi = np.asarray(current_phi, dtype=np.float64)
    target_phi = np.asarray(target_phi, dtype=np.float64)
    direction_matrices = np.asarray(direction_matrices, dtype=np.float64)

    num_samples, parameter_dim = target_phi.shape
    num_directions = int(direction_matrices.shape[0])
    delta_target = target_phi - current_phi

    design_columns = [
        (psi_matrix @ direction_matrices[direction_idx]).reshape(-1)
        for direction_idx in range(num_directions)
    ]
    design_matrix = np.stack(design_columns, axis=1)
    target_vector = delta_target.reshape(-1)

    if sample_weights is None:
        row_weights = np.ones(num_samples * parameter_dim, dtype=np.float64)
    else:
        sample_weights = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        row_weights = np.repeat(sample_weights, parameter_dim)

    weighted_design = design_matrix * row_weights[:, None]
    gram = design_matrix.T @ weighted_design
    rhs = design_matrix.T @ (row_weights * target_vector)

    direction_gram = direction_matrices.reshape(num_directions, -1)
    direction_gram = direction_gram @ direction_gram.T
    regularization = (float(ridge_alpha) + float(prior_alpha)) * direction_gram
    alpha = np.linalg.solve(gram + regularization, rhs)
    delta_weights = np.tensordot(alpha, direction_matrices, axes=(0, 0))
    return alpha, delta_weights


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


def main():
    args = parse_args()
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
    if int(args.num_inner_updates) <= 0:
        raise ValueError("`num_inner_updates` must be positive.")
    if int(args.low_rank_contact_top_k) <= 0:
        raise ValueError("`low_rank_contact_top_k` must be positive.")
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

    run_badness_by_id = compute_run_badness(candidate_run_metrics)
    run_badness = np.asarray(
        [run_badness_by_id[str(row.get("run_id", ""))] for row in candidate_rows],
        dtype=np.float64,
    )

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
    gamma = resolve_gamma(args.gamma, len(parameter_names))
    contact_mask = get_contact_mask(candidate_rows)
    validate_update_data_volume(
        candidate_run_ids=candidate_run_ids,
        candidate_rows=candidate_rows,
        contact_mask=contact_mask,
        min_new_rows_to_update=args.min_new_rows_to_update,
        min_new_contact_rows_to_update=args.min_new_contact_rows_to_update,
        min_new_runs_to_update=args.min_new_runs_to_update,
    )
    feature_matrix = build_rbf_feature_matrix(
        candidate_rows,
        feature_prefix=args.feature_prefix,
        feature_dim=centers.shape[1],
        feature_scales=feature_scales if args.feature_prefix.endswith("_raw") else None,
    )
    wrench_local = build_matrix(candidate_rows, "rbf_wrench_local", 6)
    velocity_error_local = build_matrix(candidate_rows, "rbf_velocity_error_local", 6)
    psi_matrix = compute_psi_matrix(
        feature_matrix,
        centers,
        widths,
        normalize_basis=args.normalize_basis,
    )

    label_config = build_heuristic_label_config(args)
    delta_targets, sample_weights, label_debug = build_heuristic_delta_targets(
        wrench_local=wrench_local,
        velocity_error_local=velocity_error_local,
        contact_mask=contact_mask,
        parameter_names=parameter_names,
        label_config=label_config,
        run_badness=run_badness,
    )
    heuristic_phi_targets = delta_targets / gamma[None, :]
    inner_step_count = int(args.num_inner_updates)
    per_step_base_blend = float(args.base_blend) / inner_step_count
    per_step_extra_blend = float(args.extra_blend) / inner_step_count
    max_weight_step_vector, max_weight_step_config = build_max_weight_step_vector(
        parameter_names,
        args,
    )
    per_step_max_weight_step = (
        None
        if max_weight_step_vector is None
        else max_weight_step_vector / inner_step_count
    )
    low_rank_directions = None
    low_rank_direction_matrices = None
    if args.weight_update_mode == "low_rank_palpha":
        low_rank_directions, low_rank_direction_matrices = build_low_rank_direction_matrices(
            psi_matrix,
            parameter_names=parameter_names,
            contact_mask=contact_mask,
            contact_top_k=args.low_rank_contact_top_k,
        )

    updated_weights = current_weights.copy()
    inner_update_history = []
    last_target_phi = None
    for inner_step_idx in range(inner_step_count):
        current_phi = psi_matrix @ updated_weights
        badness_blend = (
            per_step_base_blend
            + per_step_extra_blend
            * label_config.run_badness_blend_gain
            * run_badness
        )
        badness_blend = np.clip(badness_blend, 0.0, 0.95)
        target_phi = current_phi + badness_blend[:, None] * (
            heuristic_phi_targets - current_phi
        )

        if args.weight_update_mode == "full_matrix":
            solved_weights = solve_weighted_ridge(
                psi_matrix,
                target_phi,
                sample_weights=sample_weights,
                ridge_alpha=args.ridge_alpha,
                prior_weights=updated_weights,
                prior_alpha=args.prior_alpha,
            )
            alpha_coefficients = None
        elif args.weight_update_mode == "low_rank_palpha":
            alpha_coefficients, delta_weights = solve_weighted_low_rank_delta(
                psi_matrix,
                current_phi=current_phi,
                target_phi=target_phi,
                direction_matrices=low_rank_direction_matrices,
                sample_weights=sample_weights,
                ridge_alpha=args.ridge_alpha,
                prior_alpha=args.prior_alpha,
            )
            solved_weights = updated_weights + delta_weights
        else:
            raise ValueError(
                "`weight_update_mode` must be one of ['full_matrix', 'low_rank_palpha']."
            )
        next_weights = clip_weight_update(
            solved_weights,
            updated_weights,
            max_abs_step=per_step_max_weight_step,
        )
        history_item = {
            "inner_step_idx": inner_step_idx + 1,
            "delta_weight_l2_norm": float(
                np.linalg.norm(next_weights - updated_weights)
            ),
            "max_abs_weight_step": float(
                np.max(np.abs(next_weights - updated_weights))
            ),
        }
        if alpha_coefficients is not None:
            history_item["alpha_coefficients"] = np.asarray(
                alpha_coefficients,
                dtype=np.float64,
            ).tolist()
        inner_update_history.append(history_item)
        updated_weights = next_weights
        last_target_phi = target_phi

    if last_target_phi is None:
        raise RuntimeError("Internal error: no inner update was executed.")

    fit_metrics = compute_fit_metrics(
        psi_matrix,
        last_target_phi,
        updated_weights,
        sample_weights=sample_weights,
    )
    per_step_max_weight_step_metadata = (
        None
        if per_step_max_weight_step is None
        else [
            None if np.isinf(value) else float(value)
            for value in np.asarray(per_step_max_weight_step, dtype=np.float64).tolist()
        ]
    )
    update_metrics = {
        "current_weight_l2_norm": float(np.linalg.norm(current_weights)),
        "updated_weight_l2_norm": float(np.linalg.norm(updated_weights)),
        "delta_weight_l2_norm": float(np.linalg.norm(updated_weights - current_weights)),
        "max_abs_weight_step": float(np.max(np.abs(updated_weights - current_weights))),
        "num_inner_updates": inner_step_count,
        "per_step_base_blend": per_step_base_blend,
        "per_step_extra_blend": per_step_extra_blend,
        "per_step_max_weight_step": per_step_max_weight_step_metadata,
    }

    run_summary = {
        run_id: {
            **metrics,
            "badness": float(run_badness_by_id[run_id]),
        }
        for run_id, metrics in candidate_run_metrics.items()
    }
    metadata_updates = {
        "generated_by": "tools/finetune_rbf_weights_onpolicy.py",
        "source_csv": str(args.csv_path),
        "source_rbf_config": str(args.rbf_config_path),
        "source_rbf_config_resolution": getattr(args, "rbf_config_source", "unknown"),
        "num_rows_used": int(len(candidate_rows)),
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
        "weight_update_mode": args.weight_update_mode,
        "feature_scales": feature_scales.tolist(),
        "gamma": gamma.tolist(),
        "normalize_basis": bool(args.normalize_basis),
        "ridge_alpha": float(args.ridge_alpha),
        "prior_alpha": float(args.prior_alpha),
        "base_blend": float(args.base_blend),
        "extra_blend": float(args.extra_blend),
        "num_inner_updates": inner_step_count,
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
            "stiffness_force_gain": label_config.stiffness_force_gain,
            "stiffness_velocity_gain": label_config.stiffness_velocity_gain,
            "damping_contact_gain": label_config.damping_contact_gain,
            "damping_velocity_gain": label_config.damping_velocity_gain,
            "stiffness_delta_clip": label_config.stiffness_delta_clip,
            "damping_delta_clip": label_config.damping_delta_clip,
            "sample_weight_contact_gain": label_config.sample_weight_contact_gain,
            "sample_weight_velocity_gain": label_config.sample_weight_velocity_gain,
            "sample_weight_run_gain": label_config.sample_weight_run_gain,
            "run_badness_blend_gain": label_config.run_badness_blend_gain,
        },
        "label_debug": label_debug,
        "fit_metrics": fit_metrics,
        "update_metrics": update_metrics,
        "inner_update_history": inner_update_history,
        "low_rank_direction_summary": low_rank_directions,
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
    print(f"weight_update_mode: {args.weight_update_mode}")
    if low_rank_directions is not None:
        print("low_rank_direction_summary:")
        for item in low_rank_directions:
            print(
                f"  {item['name']}: basis_group={item['basis_group']}, "
                f"output_group={item['output_group']}, "
                f"basis_count={len(item['basis_active_indices'])}, "
                f"outputs={item['output_member_names']}"
            )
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
            f"  step={item['inner_step_idx']}/{inner_step_count}, "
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
        low_rank_directions=low_rank_directions,
        inner_update_history=inner_update_history,
    )
    print(f"Appended finetune log to {args.log_path}")


if __name__ == "__main__":
    main()
