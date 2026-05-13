"""
Plot position-error norm comparisons for paper figures.

Edit DATASETS below with run folders and labels. A run folder is usually
something like:

    result/my_opt_paper_1/auto_run_my_opt/my_opt_20260512_130110

The script reads `servo_loop_trace.csv` inside each run folder. The plotted
value is the norm of the translational position error between actual TCP pose
and the nominal, non-randomized vise pose:

    ||x_actual - x_vise_nominal||_2

If the CSV contains multiple tests, each test is plotted as a separate figure.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# =========================
# Hyperparameters to edit
# =========================

DATASETS = [
    {
        "relative_path": "result/0mm-5mm/Ours",
        "label": "Ours",
    },
    {
        "relative_path": "result/0mm-5mm/Direct Transfer",
        "label": "Direct Transfer",
    },
    {
        "relative_path": "result/0mm-5mm/MLP with ORAL",
        "label": "MLP with ORAL",
    },
    {
        "relative_path": "result/0mm-5mm/MS-TCN with ORAL",
        "label": "MS-TCN with ORAL",
    },
]

SERVO_DT_SEC = 0.002
SMOOTHING_WINDOW_STEPS = 1  # Moving-average window; 1 disables smoothing.
ZERO_TIME_AT_TEST_START = True
INCLUDE_FINAL_RESET = False
OUTPUT_DIR = PROJECT_ROOT / "result" / "0mm-5mm" / "position_error_norm_figures"
OUTPUT_BASENAME = "position_error_norm_comparison"
SAVE_PDF = True
DPI = 220

FIGSIZE = (7.2, 4.2)
LINEWIDTH = 1.8
TITLE_PREFIX = "Position error norm comparison"
Y_LABEL = r"$\|x_{actual} - x_{vise,nominal}\|$ (m)"
X_LABEL = "Time (s)"
GRID_ALPHA = 0.25


@dataclass
class PositionErrorSeries:
    dataset_label: str
    test_label: str
    time_sec: np.ndarray
    position_error_norm: np.ndarray
    source_csv: Path


def _read_csv_rows(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8", newline="") as file_obj:
        return list(csv.DictReader(file_obj))


def _to_float(value, default=np.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _first_existing_columns(rows: list[dict], prefixes: list[str], dim: int) -> str | None:
    if not rows:
        return None
    header = set(rows[0].keys())
    for prefix in prefixes:
        if all(f"{prefix}_{idx}" in header for idx in range(dim)):
            return prefix
    return None


def _position_error_norm_from_rows(rows: list[dict]) -> np.ndarray:
    """Return ||x_actual - x_vise_nominal|| using translational dimensions."""
    if rows and "actual_minus_nominal_vise_linear_norm" in rows[0]:
        return np.asarray(
            [
                _to_float(row.get("actual_minus_nominal_vise_linear_norm"))
                for row in rows
            ],
            dtype=np.float64,
        )

    prefix = _first_existing_columns(rows, ["actual_minus_nominal_vise"], dim=3)
    if prefix is not None:
        diff_xyz = np.asarray(
            [
                [_to_float(row.get(f"{prefix}_{idx}")) for idx in range(3)]
                for row in rows
            ],
            dtype=np.float64,
        )
        return np.linalg.norm(diff_xyz, axis=1)

    raise ValueError(
        "Could not find position-error columns. Expected "
        "`actual_minus_nominal_vise_linear_norm` or "
        "`actual_minus_nominal_vise_0..2` in servo_loop_trace.csv."
    )


def _time_from_rows(rows: list[dict]) -> np.ndarray:
    step_column = None
    for candidate in ("servo_iteration", "step_idx", "applied_target_seq"):
        if rows and candidate in rows[0]:
            step_column = candidate
            break
    if step_column is None:
        step = np.arange(len(rows), dtype=np.float64)
    else:
        step = np.asarray(
            [
                _to_float(row.get(step_column), idx)
                for idx, row in enumerate(rows)
            ],
            dtype=np.float64,
        )
    if ZERO_TIME_AT_TEST_START and step.size:
        step = step - step[0]
    return step * float(SERVO_DT_SEC)


def _valid_xy(
    time_sec: np.ndarray,
    position_error_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(time_sec) & np.isfinite(position_error_norm)
    return time_sec[valid], position_error_norm[valid]


def _moving_average_same_length(values: np.ndarray, window_steps: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    window_steps = max(1, int(window_steps))
    if window_steps <= 1 or values.size <= 1:
        return values.copy()
    window_steps = min(window_steps, int(values.size))
    kernel = np.ones(window_steps, dtype=np.float64) / float(window_steps)
    pad_left = (window_steps - 1) // 2
    pad_right = window_steps - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _group_rows_by_key(rows: list[dict], key: str) -> list[tuple[str, list[dict]]]:
    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    for row in rows:
        label = str(row.get(key, "")).strip() or "test_001"
        if not INCLUDE_FINAL_RESET and "final" in label.lower():
            continue
        if label not in groups:
            groups[label] = []
            order.append(label)
        groups[label].append(row)
    return [(label, groups[label]) for label in order]


def load_dataset(relative_path: str, label: str) -> list[PositionErrorSeries]:
    run_dir = PROJECT_ROOT / relative_path
    if not run_dir.exists():
        raise FileNotFoundError(f"Run folder does not exist: {run_dir}")
    if not run_dir.is_dir():
        raise NotADirectoryError(f"Expected a run folder, got: {run_dir}")

    csv_path = run_dir / "servo_loop_trace.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Expected servo_loop_trace.csv in: {run_dir}")

    rows = _read_csv_rows(csv_path)
    if not rows:
        return []

    key = "trace_label" if "trace_label" in rows[0] else "servo_trace_session"
    series_list: list[PositionErrorSeries] = []
    for test_label, test_rows in _group_rows_by_key(rows, key):
        position_error_norm = _position_error_norm_from_rows(test_rows)
        time_sec = _time_from_rows(test_rows)
        time_sec, position_error_norm = _valid_xy(time_sec, position_error_norm)
        if time_sec.size == 0:
            continue
        series_list.append(
            PositionErrorSeries(
                dataset_label=label,
                test_label=test_label,
                time_sec=time_sec,
                position_error_norm=position_error_norm,
                source_csv=csv_path,
            )
        )
    return series_list


def plot_test(test_idx: int, all_series: list[list[PositionErrorSeries]]) -> Path:
    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    plotted = 0
    labels_in_plot = []
    for dataset_series in all_series:
        if test_idx >= len(dataset_series):
            continue
        series = dataset_series[test_idx]
        y_plot = _moving_average_same_length(
            series.position_error_norm,
            SMOOTHING_WINDOW_STEPS,
        )
        ax.plot(
            series.time_sec,
            y_plot,
            linewidth=LINEWIDTH,
            label=series.dataset_label,
        )
        labels_in_plot.append(f"{series.dataset_label}: {series.test_label}")
        plotted += 1

    if plotted == 0:
        raise RuntimeError(f"No series available for test index {test_idx}.")

    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_title(f"{TITLE_PREFIX} - test {test_idx + 1}")
    ax.grid(True, alpha=GRID_ALPHA)
    ax.legend(frameon=False)
    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / f"{OUTPUT_BASENAME}_test_{test_idx + 1:02d}.png"
    fig.savefig(png_path)
    if SAVE_PDF:
        fig.savefig(png_path.with_suffix(".pdf"))
    plt.close(fig)

    print(f"saved {png_path}")
    for item in labels_in_plot:
        print(f"  {item}")
    return png_path


def main() -> None:
    configured = [
        item
        for item in DATASETS
        if str(item.get("relative_path", "")).strip()
    ]
    if not configured:
        raise RuntimeError("Please fill DATASETS with at least one relative_path.")

    all_series: list[list[PositionErrorSeries]] = []
    for item in configured:
        relative_path = str(item["relative_path"]).strip()
        label = str(item.get("label") or relative_path).strip()
        series = load_dataset(relative_path, label)
        all_series.append(series)
        print(f"{label}: loaded {len(series)} test(s) from {relative_path}")
        for idx, one in enumerate(series, start=1):
            print(
                f"  test {idx}: {one.test_label} | "
                f"rows={one.time_sec.size} | source={one.source_csv}"
            )

    num_tests = max(len(series) for series in all_series)
    for test_idx in range(num_tests):
        plot_test(test_idx, all_series)


if __name__ == "__main__":
    main()
