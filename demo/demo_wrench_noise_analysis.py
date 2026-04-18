import os
import sys
import time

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
from matplotlib import font_manager
from scipy import signal, stats
from developsuit.env import BaseEnv


# `BaseEnv` 的初始化配置集中放在模块顶部，便于统一调参和复用。
ENV_CONFIG = {
    # 后台六维力低通滤波线程的更新周期。
    "wrench_filter_period_sec": 0.005,
    # 六维力低通滤波截止频率；越小越平滑，越大响应越快。
    "wrench_filter_cutoff_hz": 50.0,
    # world/base 坐标变换使用的 base 位姿。
    "base_pose": np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, -0.70710678, 0.70710678],
        dtype=float,
    ),
}


def configure_matplotlib_chinese_font():
    """
    为 matplotlib 配置中文字体。

    优先使用 YaHei / Microsoft YaHei；若当前机器未安装，则自动回退到
    已安装的中文字体，避免图标题出现缺字警告。
    """
    preferred_fonts = [
        "Microsoft YaHei",
        "微软雅黑",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "AR PL UMing CN",
    ]
    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    available_fonts = [font_name for font_name in preferred_fonts if font_name in installed_fonts]

    if available_fonts:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = available_fonts + ["DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        print(f"matplotlib 中文字体已配置，当前优先字体: {available_fonts[0]}")
    else:
        print("未找到 YaHei 或其他常见中文字体，matplotlib 仍可能出现中文缺字警告。")


configure_matplotlib_chinese_font()


def record_wrench_world(
    env,
    duration_sec=5.0,
    sample_interval_sec=0.001,
):
    """按固定周期同时读取 world 系原始/滤波六维力，并返回时间轴与采样值。"""
    duration_sec = float(duration_sec)
    sample_interval_sec = float(sample_interval_sec)
    if duration_sec <= 0.0:
        raise ValueError("`duration_sec` must be positive.")
    if sample_interval_sec <= 0.0:
        raise ValueError("`sample_interval_sec` must be positive.")

    start_time = time.perf_counter()
    deadline = start_time + duration_sec
    next_sample_time = start_time
    sample_times = []
    wrench_world_samples = []
    wrench_world_filtered_samples = []

    while True:
        now = time.perf_counter()
        if now >= deadline:
            break

        wrench_world, _ = env.get_wrench_world_state()
        wrench_world_filtered, _ = env.get_wrench_world_filtered_state()
        sample_times.append(now - start_time)
        wrench_world_samples.append(np.asarray(wrench_world, dtype=float))
        wrench_world_filtered_samples.append(
            np.asarray(wrench_world_filtered, dtype=float)
        )

        next_sample_time += sample_interval_sec
        sleep_sec = next_sample_time - time.perf_counter()
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)
        else:
            next_sample_time = time.perf_counter()

    if not wrench_world_samples:
        empty_wrench = np.zeros((0, 6), dtype=float)
        return np.zeros(0, dtype=float), empty_wrench, empty_wrench

    return (
        np.asarray(sample_times, dtype=float),
        np.asarray(wrench_world_samples, dtype=float),
        np.asarray(wrench_world_filtered_samples, dtype=float),
    )


def plot_wrench_world(sample_times, wrench_world_samples, wrench_world_filtered_samples):
    """将 world 系原始/滤波六维力的 6 个分量画在同一张图上。"""
    labels = ["fx", "fy", "fz", "mx", "my", "mz"]
    fig, axes = plt.subplots(6, 1, figsize=(12, 16), sharex=True, constrained_layout=True)
    for idx, label in enumerate(labels):
        axes[idx].plot(
            sample_times,
            wrench_world_samples[:, idx],
            label=f"{label}_raw",
            linewidth=1.0,
            alpha=0.75,
        )
        axes[idx].plot(
            sample_times,
            wrench_world_filtered_samples[:, idx],
            label=f"{label}_filtered",
            linewidth=1.4,
        )
        axes[idx].set_ylabel(label)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].legend(loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Wrench in World Frame: Raw vs Filtered")
    plt.show()


def analyze_wrench_white_noise(sample_times, wrench_samples, *, series_name):
    """
    分析六维力数据中的白噪音尺度。

    这里给出两类量：
    - `std_raw`: 原始序列整体标准差，包含低频漂移和白噪声
    - `sigma_white`: 用一阶差分估计的白噪声标准差
      对白噪声 `x[n] ~ N(0, sigma^2)`，有
      `std(x[n] - x[n-1]) = sqrt(2) * sigma`
    """
    if len(sample_times) < 2 or len(wrench_samples) < 2:
        raise ValueError("采样点数量不足，无法进行白噪音分析。")

    labels = ["fx", "fy", "fz", "mx", "my", "mz"]
    sample_times = np.asarray(sample_times, dtype=float).reshape(-1)
    wrench_samples = np.asarray(wrench_samples, dtype=float).reshape(-1, 6)

    dt = np.diff(sample_times)
    mean_dt = float(np.mean(dt))
    sample_rate_hz = 1.0 / mean_dt if mean_dt > 0.0 else float("nan")

    means = np.mean(wrench_samples, axis=0)
    std_raw = np.std(wrench_samples, axis=0, ddof=1)
    diff_std = np.std(np.diff(wrench_samples, axis=0), axis=0, ddof=1)
    sigma_white = diff_std / np.sqrt(2.0)
    white_noise_peak_to_peak_6sigma = 6.0 * sigma_white

    print(f"\n六维力白噪音分析结果 | {series_name}")
    print(
        f"采样点数: {len(sample_times)}, "
        f"平均采样周期: {mean_dt * 1000:.3f} ms, "
        f"估计采样频率: {sample_rate_hz:.2f} Hz"
    )
    print(
        "说明: `std_raw` 含低频漂移；`sigma_white` 是基于相邻差分估计的"
        "白噪声标准差。"
    )
    print(
        f"{'axis':>4} | {'mean':>12} | {'std_raw':>12} | "
        f"{'sigma_white':>12} | {'6sigma_pp':>12}"
    )
    print("-" * 66)
    for idx, label in enumerate(labels):
        print(
            f"{label:>4} | "
            f"{means[idx]:>12.6f} | "
            f"{std_raw[idx]:>12.6f} | "
            f"{sigma_white[idx]:>12.6f} | "
            f"{white_noise_peak_to_peak_6sigma[idx]:>12.6f}"
        )

    return {
        "series_name": series_name,
        "sample_rate_hz": sample_rate_hz,
        "mean_dt_sec": mean_dt,
        "means": means,
        "std_raw": std_raw,
        "sigma_white": sigma_white,
        "white_noise_peak_to_peak_6sigma": white_noise_peak_to_peak_6sigma,
    }


def _autocorr_coefficients(values, max_lag):
    """返回去均值序列的自相关系数。"""
    values = np.asarray(values, dtype=float).reshape(-1)
    values = values - np.mean(values)
    variance = float(np.var(values))
    if len(values) < 2 or np.isclose(variance, 0.0):
        return np.arange(0, max_lag + 1, dtype=int), np.zeros(max_lag + 1, dtype=float)

    max_lag = min(int(max_lag), len(values) - 1)
    acf = np.empty(max_lag + 1, dtype=float)
    acf[0] = 1.0
    for lag in range(1, max_lag + 1):
        acf[lag] = np.dot(values[:-lag], values[lag:]) / ((len(values) - lag) * variance)
    return np.arange(0, max_lag + 1, dtype=int), acf


def _classify_noise_type(
    *,
    spectral_slope_db_dec,
    spectral_flatness,
    low_freq_energy_ratio,
    peak_to_median_ratio,
    max_abs_autocorr_nonzero,
):
    """根据几个经验特征给出噪声类型的启发式判断。"""
    if peak_to_median_ratio > 12.0:
        return "明显窄带/周期噪声主导"
    if low_freq_energy_ratio > 0.7 and spectral_slope_db_dec < -12.0:
        return "强低频漂移或随机游走型噪声主导"
    if spectral_slope_db_dec < -7.0 and spectral_flatness < 0.35:
        return "更像有色噪声（偏粉红/低频增强）"
    if (
        abs(spectral_slope_db_dec) < 3.0
        and spectral_flatness > 0.5
        and low_freq_energy_ratio < 0.35
        and max_abs_autocorr_nonzero < 0.15
        and peak_to_median_ratio < 6.0
    ):
        return "更接近白噪声"
    if max_abs_autocorr_nonzero > 0.3 or low_freq_energy_ratio > 0.45:
        return "混合噪声（白噪声 + 低频相关噪声）"
    return "混合噪声（可能含白噪声、色噪声或弱周期成分）"


def analyze_wrench_noise_type(sample_times, wrench_samples, *, series_name):
    """
    从时域和频域共同分析六维力噪声类型。

    诊断指标包括：
    - 线性去趋势后的自相关
    - Welch PSD 的谱斜率
    - 谱平坦度（越接近 1 越像白噪声）
    - 低频能量占比（越高越像漂移/色噪声）
    - 最强窄带峰 / PSD 中位数（越高越像周期干扰）
      - 偏度 / 峰度 / 正态性检验
    """
    if len(sample_times) < 32 or len(wrench_samples) < 32:
        raise ValueError("采样点数量不足，无法进行噪声类型分析。")

    labels = ["fx", "fy", "fz", "mx", "my", "mz"]
    sample_times = np.asarray(sample_times, dtype=float).reshape(-1)
    wrench_samples = np.asarray(wrench_samples, dtype=float).reshape(-1, 6)

    dt = np.diff(sample_times)
    mean_dt = float(np.mean(dt))
    sample_rate_hz = 1.0 / mean_dt if mean_dt > 0.0 else float("nan")
    nyquist_hz = 0.5 * sample_rate_hz
    nperseg = min(1024, len(sample_times))
    acf_max_lag = min(200, len(sample_times) // 4)

    analysis_results = {
        "series_name": series_name,
        "sample_rate_hz": sample_rate_hz,
        "mean_dt_sec": mean_dt,
        "per_axis": {},
    }

    print(f"\n六维力噪声类型分析结果 | {series_name}")
    print(
        f"采样点数: {len(sample_times)}, "
        f"平均采样周期: {mean_dt * 1000:.3f} ms, "
        f"估计采样频率: {sample_rate_hz:.2f} Hz, "
        f"Nyquist: {nyquist_hz:.2f} Hz"
    )

    for axis_idx, axis_name in enumerate(labels):
        raw_values = wrench_samples[:, axis_idx]
        detrended_values = signal.detrend(raw_values, type="linear")

        freqs_hz, psd = signal.welch(
            detrended_values,
            fs=sample_rate_hz,
            nperseg=nperseg,
            detrend=False,
            scaling="density",
        )
        positive_mask = freqs_hz > 0.0
        freqs_pos = freqs_hz[positive_mask]
        psd_pos = psd[positive_mask]

        if len(freqs_pos) == 0:
            raise RuntimeError(f"{axis_name} 频谱为空，无法分析。")

        fit_mask = (freqs_pos >= max(1.0, sample_rate_hz / len(sample_times))) & (
            freqs_pos <= max(2.0, min(0.4 * nyquist_hz, 200.0))
        )
        if np.count_nonzero(fit_mask) < 2:
            fit_mask = np.ones_like(freqs_pos, dtype=bool)

        log_freq = np.log10(freqs_pos[fit_mask])
        log_psd = np.log10(np.maximum(psd_pos[fit_mask], 1e-20))
        spectral_slope_db_dec = float(np.polyfit(log_freq, log_psd, deg=1)[0] * 10.0)

        psd_mean = float(np.mean(psd_pos))
        psd_geo = float(np.exp(np.mean(np.log(np.maximum(psd_pos, 1e-20)))))
        spectral_flatness = psd_geo / psd_mean if psd_mean > 0.0 else float("nan")

        low_freq_cutoff_hz = min(5.0, 0.05 * nyquist_hz)
        low_freq_mask = freqs_pos <= low_freq_cutoff_hz
        total_psd_energy = float(np.sum(psd_pos))
        low_freq_energy = float(np.sum(psd_pos[low_freq_mask]))
        low_freq_energy_ratio = (
            low_freq_energy / total_psd_energy if total_psd_energy > 0.0 else float("nan")
        )

        peak_index = int(np.argmax(psd_pos))
        dominant_freq_hz = float(freqs_pos[peak_index])
        peak_psd = float(psd_pos[peak_index])
        median_psd = float(np.median(psd_pos))
        peak_to_median_ratio = peak_psd / max(median_psd, 1e-20)

        lag_indices, acf = _autocorr_coefficients(detrended_values, max_lag=acf_max_lag)
        max_abs_autocorr_nonzero = (
            float(np.max(np.abs(acf[1:]))) if len(acf) > 1 else 0.0
        )

        skewness = float(stats.skew(detrended_values, bias=False))
        excess_kurtosis = float(stats.kurtosis(detrended_values, fisher=True, bias=False))
        normaltest_result = stats.normaltest(detrended_values)
        normaltest_pvalue = float(normaltest_result.pvalue)

        noise_type = _classify_noise_type(
            spectral_slope_db_dec=spectral_slope_db_dec,
            spectral_flatness=spectral_flatness,
            low_freq_energy_ratio=low_freq_energy_ratio,
            peak_to_median_ratio=peak_to_median_ratio,
            max_abs_autocorr_nonzero=max_abs_autocorr_nonzero,
        )

        analysis_results["per_axis"][axis_name] = {
            "dominant_freq_hz": dominant_freq_hz,
            "spectral_slope_db_dec": spectral_slope_db_dec,
            "spectral_flatness": spectral_flatness,
            "low_freq_energy_ratio": low_freq_energy_ratio,
            "peak_to_median_ratio": peak_to_median_ratio,
            "max_abs_autocorr_nonzero": max_abs_autocorr_nonzero,
            "skewness": skewness,
            "excess_kurtosis": excess_kurtosis,
            "normaltest_pvalue": normaltest_pvalue,
            "noise_type": noise_type,
            "freqs_hz": freqs_hz,
            "psd": psd,
            "acf_lags": lag_indices,
            "acf": acf,
        }

        print(f"\n[{axis_name}] {noise_type}")
        print(
            f"dominant_freq={dominant_freq_hz:.3f} Hz, "
            f"slope={spectral_slope_db_dec:.3f} dB/dec, "
            f"flatness={spectral_flatness:.3f}, "
            f"low_freq_ratio={low_freq_energy_ratio:.3f}"
        )
        print(
            f"peak/median PSD={peak_to_median_ratio:.3f}, "
            f"max|acf(lag>0)|={max_abs_autocorr_nonzero:.3f}, "
            f"skew={skewness:.3f}, excess_kurtosis={excess_kurtosis:.3f}, "
            f"normal_p={normaltest_pvalue:.3e}"
        )

    return analysis_results


def plot_wrench_noise_diagnostics(noise_analysis):
    """绘制每个通道的功率谱和自相关诊断图。"""
    labels = ["fx", "fy", "fz", "mx", "my", "mz"]
    fig, axes = plt.subplots(6, 2, figsize=(14, 18), constrained_layout=True)
    series_name = noise_analysis.get("series_name", "unknown")

    for row_idx, axis_name in enumerate(labels):
        axis_result = noise_analysis["per_axis"][axis_name]

        psd_ax = axes[row_idx, 0]
        freqs_hz = np.asarray(axis_result["freqs_hz"], dtype=float)
        psd = np.asarray(axis_result["psd"], dtype=float)
        positive_mask = freqs_hz > 0.0
        psd_ax.semilogy(freqs_hz[positive_mask], psd[positive_mask], linewidth=1.0)
        psd_ax.set_ylabel(axis_name)
        psd_ax.set_xlabel("Frequency (Hz)")
        psd_ax.grid(True, alpha=0.3)
        psd_ax.set_title(
            f"{axis_name} PSD | {axis_result['noise_type']}",
            fontsize=10,
        )

        acf_ax = axes[row_idx, 1]
        lags = np.asarray(axis_result["acf_lags"], dtype=int)
        acf = np.asarray(axis_result["acf"], dtype=float)
        acf_ax.plot(lags, acf, linewidth=1.0)
        acf_ax.axhline(0.0, color="k", linewidth=0.8, alpha=0.5)
        acf_ax.set_xlabel("Lag")
        acf_ax.set_ylabel("ACF")
        acf_ax.grid(True, alpha=0.3)
        acf_ax.set_title(
            f"{axis_name} ACF | max|acf|={axis_result['max_abs_autocorr_nonzero']:.3f}",
            fontsize=10,
        )

    fig.suptitle(f"Wrench Noise Diagnostics | {series_name}", fontsize=14)
    plt.show()


def main():
    print(f"当前demo为：\n"
          "六维力（world系原始值与滤波值）绘图，与噪音分析。不动机械臂。")

    user_input = input("\n是否确认启动demo？[y/N]: ").strip().lower()
    if user_input not in {"y", "yes"}:
        raise RuntimeError("Demo cancelled by user.")
    env = BaseEnv(get_data_path, config=ENV_CONFIG)

    env.reset(reset_joint_pose=False, reset_gripper=False)

    monitor_duration_sec = 5
    monitor_interval_sec = 0.001
    print(
        f"开始采样 world 系原始/滤波六维力，持续 {monitor_duration_sec:.3f}s，"
        f"目标采样周期 {monitor_interval_sec * 1000:.1f}ms。"
    )
    sample_times, wrench_world_samples, wrench_world_filtered_samples = record_wrench_world(
        env,
        duration_sec=monitor_duration_sec,
        sample_interval_sec=monitor_interval_sec,
    )
    print(f"共采样 {len(sample_times)} 次六维力数据。")
    print(f"pose: {env.get_tcp_pose_base_state()}")

    if env is not None:
            env.close()
    if rclpy.ok():
        rclpy.shutdown()

    if len(sample_times) > 0:
        analyze_wrench_white_noise(
            sample_times,
            wrench_world_samples,
            series_name="world_raw",
        )
        analyze_wrench_white_noise(
            sample_times,
            wrench_world_filtered_samples,
            series_name="world_filtered",
        )
        noise_analysis_raw = analyze_wrench_noise_type(
            sample_times,
            wrench_world_samples,
            series_name="world_raw",
        )
        noise_analysis_filtered = analyze_wrench_noise_type(
            sample_times,
            wrench_world_filtered_samples,
            series_name="world_filtered",
        )
        plot_wrench_world(
            sample_times,
            wrench_world_samples,
            wrench_world_filtered_samples,
        )
        plot_wrench_noise_diagnostics(noise_analysis_raw)
        plot_wrench_noise_diagnostics(noise_analysis_filtered)
    else:
        print("未采集到六维力数据，跳过绘图。")
    


if __name__ == "__main__":
    main()
