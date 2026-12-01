import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.ticker import MultipleLocator, PercentFormatter

from upkeep.paths import PROJECT_ROOT, data_dir
from upkeep.stream.faults import fault_info, load_events

GUST_FACTOR_LIMIT = 1.5
WINDOW = pd.Timedelta(days=7)
READINGS_PER_WINDOW = 7 * 24 * 6
MIN_COVERAGE = 0.5
MIN_WIND = 4.0
STRONG_GUST_QUANTILE = 0.9
MIN_WINDY_READINGS = 72

NORMAL = "normal"
BEFORE_FAULT = "before_fault"
GROUP_LABELS = {NORMAL: "Normal week", BEFORE_FAULT: "Week before a fault"}

MEASURES = {
    "strong_gust_share": (
        "Strong gusts (wind at least 4 m/s)",
        "Windy readings with a strong gust (%)",
    ),
    "alert_gust_share": (
        "Alert gust rule (gust factor at least 1.5)",
        "Readings the alert rule calls gusty (%)",
    ),
}


def load_dataset(path):
    columns = ["timestamp", "turbine_id", "row_id", "wind_speed_avg", "gust_factor"]
    data = pd.read_csv(path, sep=";", usecols=columns, parse_dates=["timestamp"])
    return data.sort_values("timestamp", kind="stable").reset_index(drop=True)


def healthy_end(data, fault_start):
    if fault_start is None:
        return data["timestamp"].max()
    return fault_start - WINDOW


def window_ends(data, fault_start):
    ends = []
    end = data["timestamp"].min() + WINDOW
    last_end = healthy_end(data, fault_start)
    while end <= last_end:
        ends.append((NORMAL, end))
        end += WINDOW
    if fault_start is not None:
        ends.append((BEFORE_FAULT, fault_start))
    return ends


def strong_gust_thresholds(datasets, fault_starts):
    healthy_parts = []
    for number, data in datasets.items():
        healthy = data[data["timestamp"] < healthy_end(data, fault_starts[number])]
        healthy_parts.append(healthy[healthy["wind_speed_avg"] >= MIN_WIND])
    healthy = pd.concat(healthy_parts)
    return healthy.groupby("turbine_id")["gust_factor"].quantile(STRONG_GUST_QUANTILE).to_dict()


def measure_window(data, end, threshold):
    in_window = (data["timestamp"] >= end - WINDOW) & (data["timestamp"] < end)
    window = data[in_window]
    gust_factor = window["gust_factor"]
    windy = window["wind_speed_avg"] >= MIN_WIND
    windy_readings = int(windy.sum())
    if windy_readings >= MIN_WINDY_READINGS:
        strong_gust_share = float((windy & (gust_factor >= threshold)).sum() / windy_readings)
    else:
        strong_gust_share = np.nan
    return {
        "readings": len(window),
        "coverage": len(window) / READINGS_PER_WINDOW,
        "alert_gust_count": int((gust_factor >= GUST_FACTOR_LIMIT).sum()),
        "alert_gust_share": float((gust_factor >= GUST_FACTOR_LIMIT).mean()) if len(window) else np.nan,
        "windy_readings": windy_readings,
        "strong_gust_share": strong_gust_share,
    }


def build_windows(datasets, fault_starts):
    thresholds = strong_gust_thresholds(datasets, fault_starts)
    rows = []
    for number, data in datasets.items():
        turbine = data["turbine_id"].iloc[0]
        for group, end in window_ends(data, fault_starts[number]):
            row = {
                "dataset_id": f"A-{number}",
                "turbine_id": f"A-T{turbine}",
                "group": group,
                "window_end": end,
                "strong_gust_threshold": round(thresholds[turbine], 3),
            }
            row.update(measure_window(data, end, thresholds[turbine]))
            rows.append(row)
    windows = pd.DataFrame(rows)
    windows["enough_data"] = windows["coverage"] >= MIN_COVERAGE
    return windows


def format_p(p):
    return "p < 0.01" if p < 0.01 else f"p = {p:.2f}"


def sign_test_p(above, total):
    if total == 0:
        return None
    smaller = min(above, total - above)
    tail = sum(math.comb(total, k) for k in range(smaller + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def compare(windows, measure):
    usable = windows[windows["enough_data"] & windows[measure].notna()]
    normal = usable[usable["group"] == NORMAL]
    before = usable[usable["group"] == BEFORE_FAULT]
    normal_medians = normal.groupby("turbine_id")[measure].median()

    compared = before[before["turbine_id"].isin(normal_medians.index)]
    above = int((compared[measure] > compared["turbine_id"].map(normal_medians)).sum())
    total = len(compared)
    return {
        "measure": measure,
        "normal_weeks": len(normal),
        "fault_weeks": len(before),
        "normal_median": float(normal[measure].median()) if len(normal) else None,
        "fault_median": float(before[measure].median()) if len(before) else None,
        "fault_weeks_compared": total,
        "fault_weeks_above_turbine_normal": above,
        "sign_test_p": sign_test_p(above, total),
    }


def takeaway(result):
    above = result["fault_weeks_above_turbine_normal"]
    total = result["fault_weeks_compared"]
    p = result["sign_test_p"]
    if total == 0 or p is None:
        return "Not enough data to compare gusts before faults with normal weeks."
    if p < 0.05 and above > total / 2:
        opening = "Gustier before faults"
    elif p < 0.05:
        opening = "Calmer before faults"
    else:
        opening = "No clear gust signal before faults"
    return (
        f"{opening}: the week before a fault had a median strong-gust share of "
        f"{result['fault_median']:.1%} vs {result['normal_median']:.1%} in normal weeks, "
        f"and {above} of {total} fault weeks were above their own turbine's usual level "
        f"(sign test {format_p(p)})."
    )


def alert_rule_finding(result):
    above = result["fault_weeks_above_turbine_normal"]
    total = result["fault_weeks_compared"]
    p = result["sign_test_p"]
    if total == 0 or p is None:
        return ""
    below = total - above
    return (
        f"The shipped alert rule called {result['fault_median']:.1%} of readings gusty in the week "
        f"before a fault vs {result['normal_median']:.1%} in normal weeks; {below} of {total} fault "
        f"weeks were below their own turbine's usual level (sign test {format_p(p)})."
    )


def saturation_share(datasets):
    gust_factor = pd.concat([data["gust_factor"] for data in datasets.values()]).dropna()
    return float((gust_factor >= GUST_FACTOR_LIMIT).mean())


NORMAL_COLOUR = "#2a78d6"
FAULT_COLOUR = "#eb6834"
TEXT_COLOUR = "#0b0b0b"
MUTED_COLOUR = "#52514e"
GRID_COLOUR = "#e4e3df"


def jitter(count):
    if count <= 1:
        return np.zeros(count)
    return (np.arange(count) * 0.618034 % 1.0 - 0.5) * 0.5


def draw_panel(axis, windows, measure, title):
    usable = windows[windows["enough_data"] & windows[measure].notna()]
    groups = [NORMAL, BEFORE_FAULT]
    for slot, group in enumerate(groups):
        values = usable.loc[usable["group"] == group, measure].to_numpy()
        x = slot + jitter(len(values))
        if group == NORMAL:
            axis.scatter(x, values, s=12, color=NORMAL_COLOUR, alpha=0.45, linewidths=0, zorder=2)
        else:
            axis.scatter(x, values, s=42, color=FAULT_COLOUR, edgecolors="white", linewidths=1.5, zorder=3)
        if len(values):
            median = float(np.median(values))
            axis.hlines(median, slot - 0.32, slot + 0.32, color=TEXT_COLOUR, linewidth=2, zorder=4)
            label = axis.text(slot + 0.32, median, f"median {median:.1%}", ha="right", va="bottom",
                              fontsize=9, fontweight="bold", color=TEXT_COLOUR, zorder=5)
            label.set_path_effects([patheffects.withStroke(linewidth=3, foreground="white")])

    axis.set_xticks(range(len(groups)))
    axis.set_xticklabels([
        f"{GROUP_LABELS[group]} (n = {int((usable['group'] == group).sum())})" for group in groups
    ])
    axis.set_xlim(-0.6, len(groups) - 0.4)
    low = usable[measure].min() if len(usable) else 0.0
    if low > 0.5:
        axis.set_ylim(bottom=math.floor(low * 10) / 10, top=1.01)
        axis.yaxis.set_major_locator(MultipleLocator(0.05))
    else:
        axis.set_ylim(bottom=0)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT_COLOUR)
    axis.grid(axis="y", color=GRID_COLOUR, linewidth=1)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(MUTED_COLOUR)
    axis.tick_params(colors=MUTED_COLOUR, length=0, labelsize=9)


def chart_figure(windows):
    figure, axes = plt.subplots(1, 2, figsize=(12, 6))
    for axis, (measure, (title, y_label)) in zip(axes, MEASURES.items()):
        draw_panel(axis, windows, measure, title)
        axis.set_ylabel(y_label, fontsize=10, color=TEXT_COLOUR)
        axis.set_xlabel("Week type", fontsize=10, color=TEXT_COLOUR)
    figure.suptitle("Gust exposure before faults vs normal weeks (Farm A)",
                    fontsize=14, fontweight="bold", color=TEXT_COLOUR)
    figure.tight_layout()
    return figure


def load_all(root):
    events = load_events(root / "event_info.csv")
    datasets = {}
    fault_starts = {}
    unknown_fault_start = []
    for path in sorted(root.glob("cln/*_cln.csv"), key=lambda p: int(p.name.split("_")[0])):
        number = path.name.split("_")[0]
        data = load_dataset(path)
        info = fault_info(number, data, events)
        if info.fault_event is not None and info.fault_start is None:
            unknown_fault_start.append(info.dataset_id)
            continue
        datasets[number] = data
        fault_starts[number] = info.fault_start
    return datasets, fault_starts, unknown_fault_start


def main():
    parser = argparse.ArgumentParser(description="Compare gust exposure before faults with normal weeks.")
    parser.add_argument("--data-dir", type=Path, default=data_dir())
    parser.add_argument("--windows-output", type=Path, default=PROJECT_ROOT / "gust_study_windows.csv")
    parser.add_argument("--summary-output", type=Path, default=PROJECT_ROOT / "gust_study_summary.csv")
    parser.add_argument("--chart-output", type=Path, default=PROJECT_ROOT / "gust_study.png")
    args = parser.parse_args()

    datasets, fault_starts, unknown_fault_start = load_all(args.data_dir)
    if not datasets:
        parser.error(f"No cln/*_cln.csv files found in {args.data_dir}")

    windows = build_windows(datasets, fault_starts)
    results = [compare(windows, measure) for measure in MEASURES]
    line = takeaway(results[0])
    saturation = saturation_share(datasets)

    windows.to_csv(args.windows_output, index=False)
    pd.DataFrame(results).to_csv(args.summary_output, index=False)
    figure = chart_figure(windows)
    figure.savefig(args.chart_output, dpi=150)
    plt.close(figure)

    print(pd.DataFrame(results).to_string(index=False))
    print(f"\nReadings with gust factor >= {GUST_FACTOR_LIMIT}: {saturation:.1%}")
    if unknown_fault_start:
        print(f"Left out (data ends before the fault start): {', '.join(unknown_fault_start)}")
    print(f"\nTakeaway: {line}")
    print(f"Alert rule: {alert_rule_finding(results[1])}")
    print(f"\nSaved {args.windows_output}, {args.summary_output} and {args.chart_output}")


if __name__ == "__main__":
    main()
