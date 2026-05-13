"""
Plot force-norm comparisons for paper figures.

Edit DATASETS below with four run folders and labels. A run folder is usually
something like:

    result/my_opt_paper_1/auto_run_my_opt/my_opt_20260512_130110

The script first tries to read `servo_loop_trace.csv` inside each run folder.
If that file is absent, it falls back to the rollout CSV referenced by the
run's `*_results.json` file, such as `baseline_rollout_samples.csv` or
`my_opt_rollout_samples.csv`.
"""

from __future__ import annotations

import csv
import json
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
        "relative_path": "result/vise_81mm_rdm_0-5mm/Ours",
        "label": "Ours",
    },
    {
        "relative_path": "result/vise_81mm_rdm_0-5mm/Direct Transfer",
        "label": "Direct Transfer",
    },
    {
        "relative_path": "result/vise_81mm_rdm_0-5mm/MLP with ORAL",
        "label": "MLP with ORAL",
    },
    {
        "relative_path": "result/vise_81mm_rdm_0-5mm/MS-TCN with ORAL",
        "label": "MS-TCN with ORAL",
    },
]

SERVO_DT_SEC = 0.002
SMOOTHING_WINDOW_STEPS = 1  # Moving-average window; 1 disables smoothing.
ZERO_TIME_AT_TEST_START = True
INCLUDE_FINAL_RESET = False
OUTPUT_DIR = PROJECT_ROOT / "result" / "vise_81mm_rdm_0-5mm" / "force_norm_figures"
OUTPUT_BASENAME = "force_norm_comparison"
SAVE_PDF = True
DPI = 220

FIGSIZE = (7.2, 4.2)
LINEWIDTH = 1.8
TITLE_PREFIX = "Force norm comparison"
Y_LABEL = r"$\|F\|$ (N)"
X_LABEL = "Time (s)"
GRID_ALPHA = 0.25


@dataclass
class ForceSeries:
    dataset_label: str
    test_label: str
    time_sec: np.ndarray
    force_norm: np.ndarray
    source_csv: Path


def _read_csv_rows(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8", newline="") as file_obj:
        return list(csv.DictReader(file_obj))


def _to_float(value, default=np.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _first_existing_columns(rows: list[dict], prefixes: list[str]) -> str | None:
    if not rows:
        return None
    header = set(rows[0].keys())
    for prefix in prefixes:
        if all(f"{prefix}_{idx}" in header for idx in range(3)):
            return prefix
    return None


def _force_norm_from_rows(rows: list[dict]) -> np.ndarray:
    """Return translational force norm, preferring Fx/Fy/Fz over wrench norms."""
    prefix = _first_existing_columns(rows, ["wrench_world", "rbf_wrench_world", "rbf_wrench_local"])
    if prefix is not None:
        force_xyz = np.asarray(
            [
                [_to_float(row.get(f"{prefix}_{idx}")) for idx in range(3)]
                for row in rows
            ],
            dtype=np.float64,
        )
        return np.linalg.norm(force_xyz, axis=1)

    for column in ("force_norm", "online_adm_opt_force_norm", "wrench_world_norm"):
        if rows and column in rows[0]:
            return np.asarray([_to_float(row.get(column)) for row in rows], dtype=np.float64)

    raise ValueError("Could not find force columns. Expected wrench_world_0..2 or a force norm column.")


def _time_from_rows(rows: list[dict]) -> np.ndarray:
    step_column = None
    for candidate in ("servo_iteration", "step_idx", "applied_target_seq"):
        if rows and candidate in rows[0]:
            step_column = candidate
            break
    if step_column is None:
        step = np.arange(len(rows), dtype=np.float64)
    else:
        step = np.asarray([_to_float(row.get(step_column), idx) for idx, row in enumerate(rows)], dtype=np.float64)
    if ZERO_TIME_AT_TEST_START and step.size:
        step = step - step[0]
    return step * float(SERVO_DT_SEC)


def _valid_xy(time_sec: np.ndarray, force_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(time_sec) & np.isfinite(force_norm)
    return time_sec[valid], force_norm[valid]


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


def _load_from_servo_trace(run_dir: Path, dataset_label: str) -> list[ForceSeries]:
    csv_path = run_dir / "servo_loop_trace.csv"
    if not csv_path.exists():
        return []
    rows = _read_csv_rows(csv_path)
    if not rows:
        return []
    key = "trace_label" if "trace_label" in rows[0] else "servo_trace_session"
    series_list: list[ForceSeries] = []
    for test_label, test_rows in _group_rows_by_key(rows, key):
        force_norm = _force_norm_from_rows(test_rows)
        time_sec = _time_from_rows(test_rows)
        time_sec, force_norm = _valid_xy(time_sec, force_norm)
        if time_sec.size == 0:
            continue
        series_list.append(
            ForceSeries(
                dataset_label=dataset_label,
                test_label=test_label,
                time_sec=time_sec,
                force_norm=force_norm,
                source_csv=csv_path,
            )
        )
    return series_list


def _find_results_json(run_dir: Path) -> Path | None:
    candidates = sorted(run_dir.glob("*_results.json"))
    return candidates[0] if candidates else None


def _run_ids_from_results(run_dir: Path) -> list[str]:
    results_path = _find_results_json(run_dir)
    if results_path is None:
        return []
    with results_path.open("r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)
    run_ids: list[str] = []
    for rollout in payload.get("rollouts", []):
        for run_id in rollout.get("new_run_ids", []):
            run_id = str(run_id).strip()
            if run_id:
                run_ids.append(run_id)
    return run_ids


def _find_rollout_csv(run_dir: Path) -> Path | None:
    names = ("baseline_rollout_samples.csv", "my_opt_rollout_samples.csv")
    for parent in (run_dir, *run_dir.parents):
        for name in names:
            candidate = parent / name
            if candidate.exists():
                return candidate
        if parent == PROJECT_ROOT:
            break
    return None


def _load_from_rollout_csv(run_dir: Path, dataset_label: str) -> list[ForceSeries]:
    csv_path = _find_rollout_csv(run_dir)
    if csv_path is None:
        return []
    rows = _read_csv_rows(csv_path)
    if not rows:
        return []
    wanted_run_ids = _run_ids_from_results(run_dir)
    wanted = set(wanted_run_ids)
    if wanted:
        rows = [row for row in rows if str(row.get("run_id", "")).strip() in wanted]
    if not rows:
        return []

    series_list: list[ForceSeries] = []
    for run_id, test_rows in _group_rows_by_key(rows, "run_id"):
        force_norm = _force_norm_from_rows(test_rows)
        time_sec = _time_from_rows(test_rows)
        time_sec, force_norm = _valid_xy(time_sec, force_norm)
        if time_sec.size == 0:
            continue
        series_list.append(
            ForceSeries(
                dataset_label=dataset_label,
                test_label=run_id,
                time_sec=time_sec,
                force_norm=force_norm,
                source_csv=csv_path,
            )
        )
    return series_list


def load_dataset(relative_path: str, label: str) -> list[ForceSeries]:
    run_dir = PROJECT_ROOT / relative_path
    if not run_dir.exists():
        raise FileNotFoundError(f"Run folder does not exist: {run_dir}")
    if not run_dir.is_dir():
        raise NotADirectoryError(f"Expected a run folder, got: {run_dir}")

    series = _load_from_servo_trace(run_dir, label)
    if series:
        return series
    series = _load_from_rollout_csv(run_dir, label)
    if series:
        return series
    raise FileNotFoundError(
        f"No usable CSV found for {run_dir}. Expected servo_loop_trace.csv in the run "
        "folder, or a parent baseline/my_opt rollout CSV plus *_results.json run ids."
    )


def plot_test(test_idx: int, all_series: list[list[ForceSeries]]) -> Path:
    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    plotted = 0
    labels_in_plot = []
    for dataset_series in all_series:
        if test_idx >= len(dataset_series):
            continue
        series = dataset_series[test_idx]
        force_norm_plot = _moving_average_same_length(
            series.force_norm,
            SMOOTHING_WINDOW_STEPS,
        )
        ax.plot(
            series.time_sec,
            force_norm_plot,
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

    all_series: list[list[ForceSeries]] = []
    for item in configured:
        relative_path = str(item["relative_path"]).strip()
        label = str(item.get("label") or relative_path).strip()
        series = load_dataset(relative_path, label)
        all_series.append(series)
        print(f"{label}: loaded {len(series)} test(s) from {relative_path}")
        for idx, one in enumerate(series, start=1):
            print(f"  test {idx}: {one.test_label} | rows={one.time_sec.size} | source={one.source_csv}")

    num_tests = max(len(series) for series in all_series)
    for test_idx in range(num_tests):
        plot_test(test_idx, all_series)


if __name__ == "__main__":
    main()
