import os
import sys
import time
import threading

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)
WORKSPACE_ROOT = os.path.dirname(PROJECT_ROOT)
get_data_path = os.path.join(WORKSPACE_ROOT, "rm75_act", "src", "useforRL")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if get_data_path not in sys.path:
    sys.path.insert(0, get_data_path)

import rclpy
import numpy as np
import matplotlib.pyplot as plt
from developsuit.env import RLEnv


# `BaseEnv` 的初始化配置集中放在模块顶部，便于统一调参和复用。
ENV_CONFIG = {
    # RL / 导纳控制周期。
    "admittance_dt": 0.01,
    "rl_dt": 0.01,
    # 导纳控制器参数。若需要调接触手感，优先改这一组。
    "admittance_controller": {
        # 虚拟质量 Md，对应 6 维状态 [x, y, z, rx, ry, rz]
        "md": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
        # 虚拟阻尼 Dd
        "dd": [300.0, 300.0, 300.0, 350.0, 350.0, 350.0],
        # 虚拟刚度 Kd
        "kd": [100.0, 100.0, 100.0, 80.0, 80.0, 80.0],
        # 柔顺状态相对目标允许的最大误差。当前 Kz=50 N/m，
        # 若希望稳定维持约 8~10 N 法向接触，需要允许约 0.16~0.20 m 的
        # 目标-柔顺状态误差，因此这里留少量余量。
        "max_translational_error_m": 0.2,
        "max_rotational_error_rad": 0.15,
        # 柔顺状态速度限幅
        "max_translational_speed_mps": 0.05,
        "max_rotational_speed_radps": 0.2,
    },
    # 后台六维力低通滤波线程的更新周期。
    "wrench_filter_period_sec": 0.005,
    # 六维力低通滤波截止频率；越小越平滑，越大响应越快。
    "wrench_filter_cutoff_hz": 10.0,
    # world/base 坐标变换使用的 base 位姿。
    "base_pose": np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, -0.70710678, 0.70710678],
        dtype=float,
    ),
}

CONTACT_DURATION_SEC = 12.0
HOLD_DURATION_SEC = 5.0
RECORDER_SAMPLE_INTERVAL_SEC = 0.005
DIAGNOSTIC_PRINT_INTERVAL_SEC = 0.5
CONTACT_NORMAL_FORCE_WINDOW_N = (8.0, 10.0)
CONTACT_NORMAL_FORCE_THRESHOLD_N = CONTACT_NORMAL_FORCE_WINDOW_N[0]
FORCE_HOLD_PUSH_SPEED_MPS = 0.006
FORCE_HOLD_RELEASE_SPEED_MPS = 0.006
# 主接触法向: world 系 -Z，等价于 TCP 系 +X。
CONTACT_NORMAL_WORLD_AXIS = 2
CONTACT_NORMAL_WORLD_SIGN = -1.0
CONTACT_NORMAL_TCP_AXIS = 0
CONTACT_NORMAL_TCP_SIGN = 1.0


def build_admittance_diagnostic_record(env, servo_info, *, elapsed_sec):
    """提取一条适合离线统计的导纳诊断记录。"""
    command_pose_w = servo_info.get("command_pose_w")
    if command_pose_w is None:
        command_pose_w = np.full(7, np.nan, dtype=float)
    else:
        command_pose_w = np.asarray(command_pose_w, dtype=float).reshape(7)

    actual_pose_w = np.asarray(servo_info.get("actual_pose_w"), dtype=float).reshape(7)
    actual_twist_w = np.asarray(servo_info.get("actual_twist_w"), dtype=float).reshape(6)
    wrench_world = np.asarray(servo_info.get("wrench_world"), dtype=float).reshape(6)
    wrench_tcp = np.asarray(env.wrench_tcp_filtered_clean, dtype=float).reshape(6)
    target_velocity_cmd = np.asarray(
        servo_info.get("target_velocity_cmd"),
        dtype=float,
    ).reshape(6)
    desired_state_raw_w = np.asarray(
        servo_info.get("desired_state_raw_w"),
        dtype=float,
    ).reshape(6)
    desired_state_limited_w = np.asarray(
        servo_info.get("desired_state_limited_w"),
        dtype=float,
    ).reshape(6)
    controller_twist_w = np.asarray(
        servo_info.get("controller_twist_w"),
        dtype=float,
    ).reshape(6)

    return {
        "elapsed_sec": float(elapsed_sec),
        "servo_iteration": int(servo_info.get("servo_iteration", 0)),
        "cmd_vz_mps": float(target_velocity_cmd[2]),
        "controller_vz_mps": float(controller_twist_w[2]),
        "actual_vz_mps": float(actual_twist_w[2]),
        "force_world_xyz_n": wrench_world[:3].copy(),
        "force_tcp_xyz_n": wrench_tcp[:3].copy(),
        "torque_world_xyz_nm": wrench_world[3:].copy(),
        "torque_tcp_xyz_nm": wrench_tcp[3:].copy(),
        "normal_force_world_n": float(
            CONTACT_NORMAL_WORLD_SIGN * wrench_world[CONTACT_NORMAL_WORLD_AXIS]
        ),
        "normal_force_tcp_n": float(
            CONTACT_NORMAL_TCP_SIGN * wrench_tcp[CONTACT_NORMAL_TCP_AXIS]
        ),
        "normal_force_world_abs_n": float(
            abs(CONTACT_NORMAL_WORLD_SIGN * wrench_world[CONTACT_NORMAL_WORLD_AXIS])
        ),
        "normal_force_tcp_abs_n": float(
            abs(CONTACT_NORMAL_TCP_SIGN * wrench_tcp[CONTACT_NORMAL_TCP_AXIS])
        ),
        "raw_z_w_m": float(desired_state_raw_w[2]),
        "limited_z_w_m": float(desired_state_limited_w[2]),
        "command_xyz_w_m": command_pose_w[:3].copy(),
        "actual_xyz_w_m": actual_pose_w[:3].copy(),
        "tracking_error_xyz_m": (actual_pose_w[:3] - command_pose_w[:3]).copy(),
        "command_z_w_m": float(command_pose_w[2]),
        "actual_z_w_m": float(actual_pose_w[2]),
        "z_tracking_error_m": float(actual_pose_w[2] - command_pose_w[2]),
        "fz_world_n": float(wrench_world[2]),
        "fz_tcp_n": float(wrench_tcp[2]),
        "target_translation_clip_m": float(
            servo_info.get("target_translation_clip_m", 0.0)
        ),
        "target_rotation_clip_rad": float(
            servo_info.get("target_rotation_clip_rad", 0.0)
        ),
        "translation_clip_hit": bool(
            servo_info.get("target_translation_clip_m", 0.0) > 1e-5
        ),
        "speed_clip_hit": bool(
            servo_info.get("translational_speed_clip_active", False)
        ),
        "control_dt_sec": float(servo_info.get("control_dt_sec", 0.0)),
        "raw_dt_sec": float(servo_info.get("raw_dt_sec", 0.0)),
    }


def print_admittance_diagnostic_snapshot(env, servo_info, *, elapsed_sec, segment_label):
    """打印一行导纳诊断摘要，便于离线分析限幅与抖动来源。"""
    record = build_admittance_diagnostic_record(
        env,
        servo_info,
        elapsed_sec=elapsed_sec,
    )

    print(
        f"[Diag][{segment_label}] "
        f"t={record['elapsed_sec']:5.2f}s "
        f"iter={record['servo_iteration']:5d} "
        f"fn_w={record['normal_force_world_n']: .3f} "
        f"fn_tcp={record['normal_force_tcp_n']: .3f} "
        f"f_w={format_array(record['force_world_xyz_n'], precision=3)} "
        f"f_tcp={format_array(record['force_tcp_xyz_n'], precision=3)} "
        f"m_w={format_array(record['torque_world_xyz_nm'], precision=3)} "
        f"m_tcp={format_array(record['torque_tcp_xyz_nm'], precision=3)} "
        f"cmd_vz={record['cmd_vz_mps']: .4f} "
        f"xc_dot_z={record['controller_vz_mps']: .4f} "
        f"act_vz={record['actual_vz_mps']: .4f} "
        f"raw_z={record['raw_z_w_m']: .4f} "
        f"lim_z={record['limited_z_w_m']: .4f} "
        f"err_xyz={format_array(record['tracking_error_xyz_m'], precision=4)} "
        f"cmd_z={record['command_z_w_m']: .4f} "
        f"act_z={record['actual_z_w_m']: .4f} "
        f"z_err={record['z_tracking_error_m']: .4f} "
        f"fz_w={record['fz_world_n']: .3f} "
        f"fz_tcp={record['fz_tcp_n']: .3f} "
        f"clip_t={record['target_translation_clip_m']:.4f} "
        f"clip_t_hit={int(record['translation_clip_hit'])} "
        f"clip_v_hit={int(record['speed_clip_hit'])} "
        f"dt={record['control_dt_sec']:.4f} "
        f"raw_dt={record['raw_dt_sec']:.4f}"
    )


def print_admittance_diagnostic_summary(records, *, segment_label):
    """按阶段汇总关键统计量，便于快速判断性能瓶颈。"""
    if not records:
        print(f"[DiagSummary][{segment_label}] 无有效诊断记录。")
        return

    def safe_corrcoef(x, y):
        x = np.asarray(x, dtype=float).reshape(-1)
        y = np.asarray(y, dtype=float).reshape(-1)
        if x.size != y.size or x.size < 2:
            return np.nan
        if np.allclose(np.std(x), 0.0) or np.allclose(np.std(y), 0.0):
            return np.nan
        return float(np.corrcoef(x, y)[0, 1])

    fz_world = np.asarray([record["fz_world_n"] for record in records], dtype=float)
    fz_tcp = np.asarray([record["fz_tcp_n"] for record in records], dtype=float)
    force_world_xyz = np.asarray(
        [record["force_world_xyz_n"] for record in records],
        dtype=float,
    )
    force_tcp_xyz = np.asarray(
        [record["force_tcp_xyz_n"] for record in records],
        dtype=float,
    )
    torque_world_xyz = np.asarray(
        [record["torque_world_xyz_nm"] for record in records],
        dtype=float,
    )
    torque_tcp_xyz = np.asarray(
        [record["torque_tcp_xyz_nm"] for record in records],
        dtype=float,
    )
    normal_force_world = np.asarray(
        [record["normal_force_world_n"] for record in records],
        dtype=float,
    )
    normal_force_tcp = np.asarray(
        [record["normal_force_tcp_n"] for record in records],
        dtype=float,
    )
    tracking_error_xyz = np.asarray(
        [record["tracking_error_xyz_m"] for record in records],
        dtype=float,
    )
    z_error = np.asarray(
        [record["z_tracking_error_m"] for record in records],
        dtype=float,
    )
    target_clip = np.asarray(
        [record["target_translation_clip_m"] for record in records],
        dtype=float,
    )
    controller_vz = np.asarray(
        [record["controller_vz_mps"] for record in records],
        dtype=float,
    )
    actual_vz = np.asarray(
        [record["actual_vz_mps"] for record in records],
        dtype=float,
    )
    control_dt = np.asarray(
        [record["control_dt_sec"] for record in records],
        dtype=float,
    )
    raw_dt = np.asarray(
        [record["raw_dt_sec"] for record in records],
        dtype=float,
    )
    translation_clip_ratio = float(
        np.mean([record["translation_clip_hit"] for record in records])
    )
    speed_clip_ratio = float(
        np.mean([record["speed_clip_hit"] for record in records])
    )
    vz_gap = actual_vz - controller_vz
    fn_w_to_mw_x_corr = safe_corrcoef(normal_force_world, torque_world_xyz[:, 0])
    fn_w_to_mw_y_corr = safe_corrcoef(normal_force_world, torque_world_xyz[:, 1])
    fn_w_to_mtcp_y_corr = safe_corrcoef(normal_force_world, torque_tcp_xyz[:, 1])
    fn_w_to_mtcp_z_corr = safe_corrcoef(normal_force_world, torque_tcp_xyz[:, 2])
    fn_w_to_ftcp_z_corr = safe_corrcoef(normal_force_world, force_tcp_xyz[:, 2])
    fn_w_to_fwy_corr = safe_corrcoef(normal_force_world, force_world_xyz[:, 1])

    print(
        f"[DiagSummary][{segment_label}] "
        f"samples={len(records)} "
        f"fn_w(-fz)_mean/std/ptp={np.mean(normal_force_world):.3f}/{np.std(normal_force_world):.3f}/{np.ptp(normal_force_world):.3f} "
        f"fn_tcp(+fx)_mean/std/ptp={np.mean(normal_force_tcp):.3f}/{np.std(normal_force_tcp):.3f}/{np.ptp(normal_force_tcp):.3f} "
        f"clip_t_hit_ratio={translation_clip_ratio:.2%} "
        f"clip_t_max={np.max(target_clip):.4f} "
        f"clip_v_hit_ratio={speed_clip_ratio:.2%}"
    )
    print(
        f"[DiagSummary][{segment_label}] "
        f"fz_w_mean/std/ptp={np.mean(fz_world):.3f}/{np.std(fz_world):.3f}/{np.ptp(fz_world):.3f} "
        f"fz_tcp_mean/std/ptp={np.mean(fz_tcp):.3f}/{np.std(fz_tcp):.3f}/{np.ptp(fz_tcp):.3f} "
        f"f_w_mean={format_array(np.mean(force_world_xyz, axis=0), precision=3)} "
        f"f_w_std={format_array(np.std(force_world_xyz, axis=0), precision=3)} "
        f"f_tcp_mean={format_array(np.mean(force_tcp_xyz, axis=0), precision=3)} "
        f"f_tcp_std={format_array(np.std(force_tcp_xyz, axis=0), precision=3)}"
    )
    print(
        f"[DiagSummary][{segment_label}] "
        f"m_w_mean={format_array(np.mean(torque_world_xyz, axis=0), precision=3)} "
        f"m_w_std={format_array(np.std(torque_world_xyz, axis=0), precision=3)} "
        f"m_tcp_mean={format_array(np.mean(torque_tcp_xyz, axis=0), precision=3)} "
        f"m_tcp_std={format_array(np.std(torque_tcp_xyz, axis=0), precision=3)}"
    )
    print(
        f"[DiagSummary][{segment_label}] "
        f"corr(fn_w,m_wx)={fn_w_to_mw_x_corr:.3f} "
        f"corr(fn_w,m_wy)={fn_w_to_mw_y_corr:.3f} "
        f"corr(fn_w,m_tcp_y)={fn_w_to_mtcp_y_corr:.3f} "
        f"corr(fn_w,m_tcp_z)={fn_w_to_mtcp_z_corr:.3f} "
        f"corr(fn_w,f_tcp_z)={fn_w_to_ftcp_z_corr:.3f} "
        f"corr(fn_w,f_wy)={fn_w_to_fwy_corr:.3f}"
    )
    print(
        f"[DiagSummary][{segment_label}] "
        f"err_xyz_mean={format_array(np.mean(tracking_error_xyz, axis=0), precision=4)} "
        f"err_xyz_std={format_array(np.std(tracking_error_xyz, axis=0), precision=4)} "
        f"err_xyz_maxabs={format_array(np.max(np.abs(tracking_error_xyz), axis=0), precision=4)} "
        f"z_err_mean/std/maxabs={np.mean(z_error):.4f}/{np.std(z_error):.4f}/{np.max(np.abs(z_error)):.4f}"
    )
    print(
        f"[DiagSummary][{segment_label}] "
        f"xcdot_z_mean/std={np.mean(controller_vz):.4f}/{np.std(controller_vz):.4f} "
        f"act_vz_mean/std={np.mean(actual_vz):.4f}/{np.std(actual_vz):.4f} "
        f"vz_gap_mean/std={np.mean(vz_gap):.4f}/{np.std(vz_gap):.4f} "
        f"dt_mean/max={np.mean(control_dt):.4f}/{np.max(control_dt):.4f} "
        f"raw_dt_mean/max={np.mean(raw_dt):.4f}/{np.max(raw_dt):.4f}"
    )


def run_velocity_segment(
    env,
    velocity_cmd,
    duration_sec,
    *,
    segment_label,
    diagnostic_print_interval_sec=0.5,
    normal_force_stop_threshold_n=None,
):
    """在后台伺服持续运行时，设置一段固定速度并等待持续指定时长。"""
    velocity_cmd = np.asarray(velocity_cmd, dtype=float).reshape(6)
    duration_sec = float(duration_sec)
    diagnostic_print_interval_sec = float(diagnostic_print_interval_sec)
    if normal_force_stop_threshold_n is not None:
        normal_force_stop_threshold_n = float(normal_force_stop_threshold_n)
    if duration_sec <= 0.0:
        raise ValueError("`duration_sec` must be positive.")
    if diagnostic_print_interval_sec <= 0.0:
        raise ValueError("`diagnostic_print_interval_sec` must be positive.")
    if (
        normal_force_stop_threshold_n is not None
        and normal_force_stop_threshold_n <= 0.0
    ):
        raise ValueError("`normal_force_stop_threshold_n` must be positive.")

    env.start_servo(sync_from_robot=False)
    env.set_target_velocity(velocity_cmd)

    start_time = time.perf_counter()
    next_check_time = start_time
    next_diagnostic_time = start_time
    last_servo_info = env.get_latest_servo_info()
    diagnostic_records = []
    stop_reason = "duration_elapsed"

    while True:
        now = time.perf_counter()
        elapsed = now - start_time
        if elapsed >= duration_sec:
            break

        last_servo_info = env.get_latest_servo_info()
        if last_servo_info.get("ik_fail", False):
            raise RuntimeError("导纳控制下发过程中 IK 失败，已中止本段速度控制。")
        if last_servo_info.get("servo_error") is not None:
            raise RuntimeError(
                "导纳伺服线程异常，已中止本段速度控制。"
                f" error={last_servo_info['servo_error']}"
            )

        diagnostic_records.append(
            build_admittance_diagnostic_record(
                env,
                last_servo_info,
                elapsed_sec=elapsed,
            )
        )
        latest_record = diagnostic_records[-1]

        if now >= next_diagnostic_time:
            print_admittance_diagnostic_snapshot(
                env,
                last_servo_info,
                elapsed_sec=elapsed,
                segment_label=segment_label,
            )
            next_diagnostic_time += diagnostic_print_interval_sec

        if (
            normal_force_stop_threshold_n is not None
            and latest_record["normal_force_world_abs_n"]
            >= normal_force_stop_threshold_n
        ):
            stop_reason = (
                "normal_force_threshold: "
                f"|fn_w|={latest_record['normal_force_world_abs_n']:.3f} N "
                f">= {normal_force_stop_threshold_n:.3f} N"
            )
            print(
                f"[Diag][{segment_label}] "
                f"提前结束本段: {stop_reason}"
            )
            break

        next_check_time += float(env.rl_dt)
        sleep_sec = next_check_time - time.perf_counter()
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)
        else:
            next_check_time = time.perf_counter()

    env.set_target_velocity(np.zeros(6, dtype=float))
    print_admittance_diagnostic_summary(
        diagnostic_records,
        segment_label=segment_label,
    )
    return {
        "last_servo_info": last_servo_info,
        "diagnostic_records": diagnostic_records,
        "stop_reason": stop_reason,
    }


def run_normal_force_window_hold_segment(
    env,
    *,
    duration_sec,
    force_window_n,
    push_speed_mps,
    release_speed_mps,
    segment_label,
    diagnostic_print_interval_sec=0.5,
):
    """用一个简单外环将主法向力维持在给定窗口内。"""
    duration_sec = float(duration_sec)
    diagnostic_print_interval_sec = float(diagnostic_print_interval_sec)
    force_window_n = np.asarray(force_window_n, dtype=float).reshape(2)
    lower_force_n = float(np.min(force_window_n))
    upper_force_n = float(np.max(force_window_n))
    push_speed_mps = float(push_speed_mps)
    release_speed_mps = float(release_speed_mps)

    if duration_sec <= 0.0:
        raise ValueError("`duration_sec` must be positive.")
    if diagnostic_print_interval_sec <= 0.0:
        raise ValueError("`diagnostic_print_interval_sec` must be positive.")
    if lower_force_n <= 0.0 or upper_force_n <= 0.0:
        raise ValueError("`force_window_n` must be positive.")
    if lower_force_n >= upper_force_n:
        raise ValueError("`force_window_n` must satisfy lower < upper.")
    if push_speed_mps <= 0.0 or release_speed_mps <= 0.0:
        raise ValueError("`push_speed_mps` and `release_speed_mps` must be positive.")

    push_velocity_cmd = np.array(
        [0.0, 0.0, -push_speed_mps, 0.0, 0.0, 0.0],
        dtype=float,
    )
    release_velocity_cmd = np.array(
        [0.0, 0.0, release_speed_mps, 0.0, 0.0, 0.0],
        dtype=float,
    )
    hold_velocity_cmd = np.zeros(6, dtype=float)

    env.start_servo(sync_from_robot=False)
    env.set_target_velocity(hold_velocity_cmd)

    start_time = time.perf_counter()
    next_check_time = start_time
    next_diagnostic_time = start_time
    last_servo_info = env.get_latest_servo_info()
    diagnostic_records = []
    stop_reason = "duration_elapsed"
    last_velocity_cmd = None

    while True:
        now = time.perf_counter()
        elapsed = now - start_time
        if elapsed >= duration_sec:
            break

        last_servo_info = env.get_latest_servo_info()
        if last_servo_info.get("ik_fail", False):
            raise RuntimeError("导纳控制下发过程中 IK 失败，已中止力保持段。")
        if last_servo_info.get("servo_error") is not None:
            raise RuntimeError(
                "导纳伺服线程异常，已中止力保持段。"
                f" error={last_servo_info['servo_error']}"
            )

        diagnostic_records.append(
            build_admittance_diagnostic_record(
                env,
                last_servo_info,
                elapsed_sec=elapsed,
            )
        )
        latest_record = diagnostic_records[-1]
        normal_force_abs_n = latest_record["normal_force_world_abs_n"]

        if normal_force_abs_n < lower_force_n:
            target_velocity_cmd = push_velocity_cmd
            force_action = "push"
        elif normal_force_abs_n > upper_force_n:
            target_velocity_cmd = release_velocity_cmd
            force_action = "release"
        else:
            target_velocity_cmd = hold_velocity_cmd
            force_action = "hold"

        if last_velocity_cmd is None or not np.allclose(
            last_velocity_cmd,
            target_velocity_cmd,
            atol=1e-12,
        ):
            env.set_target_velocity(target_velocity_cmd)
            last_velocity_cmd = target_velocity_cmd.copy()

        if now >= next_diagnostic_time:
            print_admittance_diagnostic_snapshot(
                env,
                last_servo_info,
                elapsed_sec=elapsed,
                segment_label=segment_label,
            )
            print(
                f"[Diag][{segment_label}] "
                f"force_ctrl={force_action} "
                f"window=[{lower_force_n:.1f}, {upper_force_n:.1f}]N "
                f"|fn_w|={normal_force_abs_n:.3f} "
                f"cmd_vz_set={target_velocity_cmd[2]: .4f}"
            )
            next_diagnostic_time += diagnostic_print_interval_sec

        next_check_time += float(env.rl_dt)
        sleep_sec = next_check_time - time.perf_counter()
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)
        else:
            next_check_time = time.perf_counter()

    env.set_target_velocity(np.zeros(6, dtype=float))
    print_admittance_diagnostic_summary(
        diagnostic_records,
        segment_label=segment_label,
    )
    return {
        "last_servo_info": last_servo_info,
        "diagnostic_records": diagnostic_records,
        "stop_reason": stop_reason,
    }


def format_array(values, precision=4):
    values = np.asarray(values, dtype=float)
    return np.array2string(
        values,
        precision=precision,
        suppress_small=False,
        separator=", ",
    )


def start_contact_monitor_recorder(env, *, sample_interval_sec=0.005):
    """后台持续记录 world 系 clean wrench、EEF 位姿与命令位姿。"""
    sample_interval_sec = float(sample_interval_sec)
    if sample_interval_sec <= 0.0:
        raise ValueError("`sample_interval_sec` must be positive.")

    stop_event = threading.Event()
    samples = []
    start_time = time.perf_counter()

    def record_loop():
        next_sample_time = time.perf_counter()
        while not stop_event.is_set():
            now = time.perf_counter()
            pose_world, _ = env.get_eef_pose_world_state()
            servo_info = env.get_latest_servo_info()
            command_pose_w = servo_info.get("command_pose_w")
            if command_pose_w is None:
                command_pose_w = np.full(7, np.nan, dtype=float)
            wrench_clean = env.wrench_world_filtered_clean
            samples.append(
                {
                    "sample_time": now - start_time,
                    "pose_world": np.asarray(pose_world, dtype=float).reshape(7),
                    "command_pose_world": np.asarray(
                        command_pose_w,
                        dtype=float,
                    ).reshape(7),
                    "wrench_clean": np.asarray(wrench_clean, dtype=float).reshape(6),
                    "servo_iteration": int(servo_info.get("servo_iteration", 0)),
                }
            )

            next_sample_time += sample_interval_sec
            sleep_sec = next_sample_time - time.perf_counter()
            if sleep_sec > 0.0:
                stop_event.wait(sleep_sec)
            else:
                next_sample_time = time.perf_counter()

    record_thread = threading.Thread(target=record_loop, daemon=True)
    record_thread.start()
    return {
        "stop_event": stop_event,
        "record_thread": record_thread,
        "samples": samples,
    }


def stop_contact_monitor_recorder(recorder):
    """停止后台记录，并返回接触阶段监测数据。"""
    recorder["stop_event"].set()
    recorder["record_thread"].join(timeout=2.0)

    samples = recorder["samples"]
    if not samples:
        empty_pose = np.zeros((0, 7), dtype=float)
        empty_wrench = np.zeros((0, 6), dtype=float)
        return {
            "sample_times": np.zeros(0, dtype=float),
            "pose_world": empty_pose,
            "command_pose_world": empty_pose.copy(),
            "wrench_clean": empty_wrench,
            "servo_iteration": np.zeros(0, dtype=int),
        }

    return {
        "sample_times": np.asarray(
            [sample["sample_time"] for sample in samples],
            dtype=float,
        ),
        "pose_world": np.asarray(
            [sample["pose_world"] for sample in samples],
            dtype=float,
        ),
        "command_pose_world": np.asarray(
            [sample["command_pose_world"] for sample in samples],
            dtype=float,
        ),
        "wrench_clean": np.asarray(
            [sample["wrench_clean"] for sample in samples],
            dtype=float,
        ),
        "servo_iteration": np.asarray(
            [sample["servo_iteration"] for sample in samples],
            dtype=int,
        ),
    }


def plot_contact_monitor_results(results):
    """绘制接触阶段的 EEF z 位置与 world 系 clean wrench。"""
    sample_times = results["sample_times"]
    pose_world = results["pose_world"]
    command_pose_world = results["command_pose_world"]
    wrench_clean = results["wrench_clean"]

    if len(sample_times) == 0:
        raise RuntimeError("未记录到接触阶段监测数据，无法画图。")

    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
    axes[0].plot(
        sample_times,
        pose_world[:, 2],
        label="actual_pose_z_w",
        linewidth=1.6,
    )
    axes[0].plot(
        sample_times,
        command_pose_world[:, 2],
        label="command_pose_z_w",
        linewidth=1.3,
        linestyle="--",
    )
    axes[0].set_ylabel("Z Position (m)")
    axes[0].set_title("EEF Z Position in World Frame")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    labels = ["fx_clean", "fy_clean", "fz_clean", "mx_clean", "my_clean", "mz_clean"]
    for idx, label in enumerate(labels):
        axes[1].plot(
            sample_times,
            wrench_clean[:, idx],
            label=label,
            linewidth=1.2,
        )
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Wrench")
    axes[1].set_title("Clean Wrench in World Frame")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", ncol=3)
    fig.suptitle("Contact Demo Monitoring")
    plt.show()


def analyze_admittance_contact_response(
    results,
    *,
    contact_duration_sec,
    hold_duration_sec,
):
    """根据接触段输出对导纳参数做启发式分析。"""
    sample_times = results["sample_times"]
    pose_world = results["pose_world"]
    command_pose_world = results["command_pose_world"]
    wrench_clean = results["wrench_clean"]

    if len(sample_times) == 0:
        return {
            "summary": "没有记录到任何监测数据，无法分析导纳参数。",
            "metrics": {},
            "judgements": ["未生成有效采样。"],
        }

    contact_mask = sample_times <= float(contact_duration_sec)
    hold_mask = (sample_times > float(contact_duration_sec)) & (
        sample_times <= float(contact_duration_sec + hold_duration_sec)
    )
    if not np.any(contact_mask):
        contact_mask = np.ones_like(sample_times, dtype=bool)
    if not np.any(hold_mask):
        hold_mask = np.zeros_like(sample_times, dtype=bool)

    fz_contact = wrench_clean[contact_mask, 2]
    fz_hold = wrench_clean[hold_mask, 2] if np.any(hold_mask) else np.zeros(0, dtype=float)
    actual_z_contact = pose_world[contact_mask, 2]
    command_z_contact = command_pose_world[contact_mask, 2]
    z_tracking_error_contact = actual_z_contact - command_z_contact

    contact_detected = bool(np.any(fz_contact > 1.0))
    peak_fz = float(np.max(fz_contact)) if fz_contact.size else 0.0
    mean_hold_fz = float(np.mean(fz_hold)) if fz_hold.size else 0.0
    std_hold_fz = float(np.std(fz_hold)) if fz_hold.size else 0.0
    peak_to_peak_hold_fz = float(np.ptp(fz_hold)) if fz_hold.size else 0.0
    max_tracking_error_contact = (
        float(np.max(np.abs(z_tracking_error_contact)))
        if z_tracking_error_contact.size
        else 0.0
    )
    contact_displacement_z = (
        float(actual_z_contact[-1] - actual_z_contact[0])
        if actual_z_contact.size >= 2
        else 0.0
    )

    judgements = []
    if not contact_detected:
        judgements.append(
            "未检测到明显正向 fz_clean 接触峰值，可能尚未真正接触，或者下压速度/起始高度/力方向判断需要再确认。"
        )
    if peak_fz > 8.0:
        judgements.append(
            "接触峰值力偏大，当前导纳整体偏硬，建议优先降低平移刚度 Kd 或增大虚拟质量 Md。"
        )
    elif contact_detected and peak_fz < 1.5:
        judgements.append(
            "接触峰值力很小，若确认已经接触，则导纳可能偏软，或者接触推进量不足。"
        )

    if std_hold_fz > 0.8 or peak_to_peak_hold_fz > 3.0:
        judgements.append(
            "保持阶段 fz_clean 波动较大，阻尼 Dd 可能偏小，接触阶段存在振荡趋势。"
        )
    elif fz_hold.size and std_hold_fz < 0.25:
        judgements.append(
            "保持阶段 fz_clean 较平稳，阻尼表现基本正常。"
        )

    if max_tracking_error_contact > 0.01:
        judgements.append(
            "实际 z 与命令 z 的偏差较大，说明接触中柔顺偏移明显；若同时力峰值不大，导纳通常是有效的。"
        )
    elif contact_detected and max_tracking_error_contact < 0.002:
        judgements.append(
            "接触时实际 z 基本紧跟命令 z，柔顺位移偏小，导纳可能偏硬。"
        )

    if contact_detected and fz_hold.size and mean_hold_fz > 1.0 and std_hold_fz < 0.5:
        judgements.append(
            "保持阶段存在稳定正向接触力，说明当前导纳可以维持接触而没有明显发散。"
        )

    if not judgements:
        judgements.append("从当前记录看，导纳参数整体处于可用范围，可继续做更细的接触调参。")

    summary = (
        "导纳接触分析: "
        f"contact_detected={contact_detected}, "
        f"peak_fz={peak_fz:.3f} N, "
        f"hold_mean_fz={mean_hold_fz:.3f} N, "
        f"hold_std_fz={std_hold_fz:.3f} N, "
        f"max_z_tracking_error={max_tracking_error_contact:.4f} m, "
        f"contact_delta_z={contact_displacement_z:.4f} m"
    )

    return {
        "summary": summary,
        "metrics": {
            "contact_detected": contact_detected,
            "peak_fz_n": peak_fz,
            "hold_mean_fz_n": mean_hold_fz,
            "hold_std_fz_n": std_hold_fz,
            "hold_peak_to_peak_fz_n": peak_to_peak_hold_fz,
            "max_z_tracking_error_m": max_tracking_error_contact,
            "contact_delta_z_m": contact_displacement_z,
        },
        "judgements": judgements,
    }


def main():
    print(f"当前demo为：\n"
          "通过【导纳控制器】与【六维力反馈】实现物块与虎钳接触，并测试六维力输出\n"
          "！！！！！涉及接触，请确保机械臂、物块、虎钳位置摆放正确！！！！！"
          )

    user_input = input("\n是否确认启动demo？[y/N]: ").strip().lower()
    if user_input not in {"y", "yes"}:
        raise RuntimeError("Demo cancelled by user.")
    env = None
    try:
        env = RLEnv(get_data_path, config=ENV_CONFIG)

        # env.reset(reset_joint_pose=False)
        # env.reset(target_pose_b=np.array([0.1, 0.4, 0.4, 0.5, 0.5, 0.5, 0.5]))

        user_input = input("\n是否需要重新夹取物块，如果需要，则请在摆放好物块后输入1，如果无需夹取，则将直接开始接触，输入2 [1/2]: ").strip().lower()
        if user_input in {"1"}:
            env.reset(target_joint_6d=np.array([0, -1.2, 1.2, 0, 1.4, np.pi/2]))

            target_eef_pose_w = np.array([-0.019, -0.5, -0.1, 0, -0.7071068, 0, 0.7071068])
            env.move_arm_to_eef_pose_world(target_eef_pose_w)

            target_eef_pose_w = np.array([-0.119, -0.4, -0.35, 0, -0.7071068, 0, 0.7071068])
            env.move_arm_to_eef_pose_world(target_eef_pose_w)

            target_eef_pose_w = np.array([-0.119, -0.4, -0.4, 0, -0.7071068, 0, 0.7071068])
            env.move_arm_to_eef_pose_world(target_eef_pose_w)
            
            env.move_gripper(0)
            time.sleep(1)

            target_eef_pose_w = np.array([-0.119, -0.4, -0.35, 0, -0.7071068, 0, 0.7071068])
            env.move_arm_to_eef_pose_world(target_eef_pose_w)

            target_eef_pose_w = np.array([-0.019, -0.5, -0.1, 0, -0.7071068, 0, 0.7071068])
            env.move_arm_to_eef_pose_world(target_eef_pose_w)
            
        elif user_input in {"2"}:
            env.reset(reset_joint_pose=False, reset_gripper=False)
        else:
            raise RuntimeError("输入命令不合法")
        
        target_eef_pose_w = np.array([0.045, -0.682, -0.1, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        target_eef_pose_w = np.array([0.045, -0.682, -0.136, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        target_eef_pose_w = np.array([0.045, -0.682, -0.136 - 0.03, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        bias_info = env.measure_wrench_tcp_bias()
        print("已同步导纳控制器状态，并采集当前 TCP 系六维力偏置。")
        print(f"wrench_bias_tcp = {format_array(bias_info['wrench_bias_tcp'])}")
        env.start_servo(sync_from_robot=True)
        env.set_target_velocity(np.zeros(6, dtype=float))
        print("已启动后台伺服模式，接下来将通过 set_target_velocity 执行接触段。")

        recorder = start_contact_monitor_recorder(
            env,
            sample_interval_sec=RECORDER_SAMPLE_INTERVAL_SEC,
        )
        print("已开始后台记录 `wrench_clean`、EEF world pose 与 command_pose_w。")

        contact_velocity_w = np.array([0.0, 0.0, -0.01, 0.0, 0.0, 0.0], dtype=float)
        contact_segment_result = run_velocity_segment(
            env,
            velocity_cmd=contact_velocity_w,
            duration_sec=CONTACT_DURATION_SEC,
            segment_label="contact",
            diagnostic_print_interval_sec=DIAGNOSTIC_PRINT_INTERVAL_SEC,
            normal_force_stop_threshold_n=CONTACT_NORMAL_FORCE_THRESHOLD_N,
        )
        print(
            "[Contact] 接触段结束原因: "
            f"{contact_segment_result['stop_reason']}"
        )

        hold_segment_result = run_normal_force_window_hold_segment(
            env,
            duration_sec=HOLD_DURATION_SEC,
            force_window_n=CONTACT_NORMAL_FORCE_WINDOW_N,
            push_speed_mps=FORCE_HOLD_PUSH_SPEED_MPS,
            release_speed_mps=FORCE_HOLD_RELEASE_SPEED_MPS,
            segment_label="hold",
            diagnostic_print_interval_sec=DIAGNOSTIC_PRINT_INTERVAL_SEC,
        )
        print(
            "[Hold] 保持段结束原因: "
            f"{hold_segment_result['stop_reason']}"
        )

        env.stop_servo()

        target_eef_pose_w = np.array([0.045, -0.682, -0.136, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        time.sleep(1)

        monitor_results = stop_contact_monitor_recorder(
            recorder
        )
        print("已停止后台记录 `wrench_clean`、EEF world pose 与 command_pose_w。")

        target_eef_pose_w = np.array([0.045, -0.682, -0.1, 0.64085638,  0.29883624, 0.64085638, -0.29883624])
        env.move_arm_to_eef_pose_world(target_eef_pose_w)

        analysis = analyze_admittance_contact_response(
            monitor_results,
            contact_duration_sec=CONTACT_DURATION_SEC,
            hold_duration_sec=HOLD_DURATION_SEC,
        )
        print("\n导纳参数分析")
        print(analysis["summary"])
        for judgement in analysis["judgements"]:
            print(f"- {judgement}")

        plot_contact_monitor_results(monitor_results)

        print(f"pose: {env.get_tcp_pose_base_state()}")
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()
    


if __name__ == "__main__":
    main()
