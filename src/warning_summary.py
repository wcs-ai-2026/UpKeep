import argparse
import json
import statistics
from pathlib import Path

import pandas as pd

from upkeep.paths import PROJECT_ROOT, data_dir

MINUTES_PER_READING = 10
DAYS_PER_TURBINE_MONTH = 30.44
NEW_EPISODE_AFTER_HOURS = 12


def is_true(value):
    return str(value).strip().lower() == "true"


def is_false(value):
    return str(value).strip().lower() == "false"


def summarize_faults(fault_results):
    faults_total = len(fault_results)
    faults_judged = 0
    faults_warned = 0
    days_early_list = []

    for _, fault in fault_results.iterrows():
        if is_true(fault["warning_detected"]):
            faults_judged += 1
            faults_warned += 1
            days_early = fault["lead_time_hours"] / 24
            days_early_list.append(days_early)
        elif is_false(fault["warning_detected"]):
            faults_judged += 1

    if days_early_list:
        median_days_early = round(statistics.median(days_early_list), 3)
    else:
        median_days_early = None

    return {
        "faults_total": faults_total,
        "faults_judged": faults_judged,
        "faults_warned": faults_warned,
        "median_days_early": median_days_early,
    }


def load_health_readings(health_dir):
    readings = []
    for path in sorted(Path(health_dir).glob("health_*.jsonl")):
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    readings.append(json.loads(line))
    return readings


def is_healthy_time(reading, window_days):
    if reading["fault_event"] is None:
        return True
    if reading["days_to_fault"] is None:
        return False
    return reading["days_to_fault"] > window_days


def turbine_months(number_of_readings):
    minutes = number_of_readings * MINUTES_PER_READING
    days = minutes / (60 * 24)
    return days / DAYS_PER_TURBINE_MONTH


def count_false_reds(readings, window_days):
    readings_by_dataset = {}
    for reading in readings:
        dataset_id = reading["dataset_id"]
        if dataset_id not in readings_by_dataset:
            readings_by_dataset[dataset_id] = []
        readings_by_dataset[dataset_id].append(reading)

    counts = {}
    for dataset_id in sorted(readings_by_dataset):
        dataset_readings = readings_by_dataset[dataset_id]
        dataset_readings.sort(key=lambda reading: pd.Timestamp(reading["timestamp"]))

        last_red_time = None
        for reading in dataset_readings:
            if reading["health"] is None:
                continue

            turbine_id = reading["turbine_id"]
            if turbine_id not in counts:
                counts[turbine_id] = {"false_red_episodes": 0, "healthy_readings": 0}

            healthy = is_healthy_time(reading, window_days)
            if healthy:
                counts[turbine_id]["healthy_readings"] += 1

            if reading["health"] == "red":
                time = pd.Timestamp(reading["timestamp"])
                if last_red_time is None:
                    new_episode = True
                else:
                    hours_since_last_red = (time - last_red_time) / pd.Timedelta(hours=1)
                    new_episode = hours_since_last_red >= NEW_EPISODE_AFTER_HOURS
                if new_episode and healthy:
                    counts[turbine_id]["false_red_episodes"] += 1
                last_red_time = time

    return counts


def false_red_table(counts):
    rows = []
    total_episodes = 0
    total_readings = 0

    for turbine_id in sorted(counts):
        episodes = counts[turbine_id]["false_red_episodes"]
        readings = counts[turbine_id]["healthy_readings"]
        total_episodes += episodes
        total_readings += readings
        rows.append(make_rate_row(turbine_id, episodes, readings))

    rows.append(make_rate_row("all turbines", total_episodes, total_readings))
    return pd.DataFrame(rows)


def make_rate_row(name, episodes, readings):
    months = turbine_months(readings)
    if months > 0:
        rate = round(episodes / months, 3)
    else:
        rate = None
    return {
        "turbine_id": name,
        "false_red_episodes": episodes,
        "healthy_turbine_months": round(months, 3),
        "false_reds_per_turbine_month": rate,
    }


def window_days_from(fault_results):
    windows = fault_results["window_days"].dropna().unique()
    if len(windows) != 1:
        raise ValueError(f"Expected one warning window in the fault results, found {list(windows)}")
    return float(windows[0])


def build_summary(fault_results, readings):
    window_days = window_days_from(fault_results)
    faults = summarize_faults(fault_results)
    turbine_table = false_red_table(count_false_reds(readings, window_days))
    all_turbines = turbine_table.iloc[-1]
    datasets = sorted({reading["dataset_id"] for reading in readings})

    summary = pd.DataFrame([
        {"metric": "faults_warned", "value": faults["faults_warned"],
         "note": f"out of {faults['faults_judged']} faults that could be judged "
                 f"({faults['faults_total']} faults in total)"},
        {"metric": "median_days_early", "value": faults["median_days_early"],
         "note": f"median lead time of the {faults['faults_warned']} warned faults"},
        {"metric": "false_reds_per_turbine_month", "value": all_turbines["false_reds_per_turbine_month"],
         "note": f"{all_turbines['false_red_episodes']} false red episodes in "
                 f"{all_turbines['healthy_turbine_months']} healthy turbine-months"},
        {"metric": "warning_window_days", "value": window_days,
         "note": "days before each fault that count as the warning window"},
        {"metric": "datasets_with_health", "value": len(datasets),
         "note": ", ".join(datasets)},
    ])
    return summary, turbine_table


def main():
    parser = argparse.ArgumentParser(description="Summarize Farm A warning lead times and false reds.")
    parser.add_argument("--fault-results", type=Path, default=PROJECT_ROOT / "fault_eval_results.csv",
                        help="per-fault report from run_eval.py")
    parser.add_argument("--health-dir", type=Path, default=data_dir() / "live" / "eval",
                        help="folder with the replay's health_<dataset_id>.jsonl files")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "warning_summary.csv")
    parser.add_argument("--turbine-output", type=Path, default=PROJECT_ROOT / "false_reds_by_turbine.csv")
    args = parser.parse_args()

    if not args.fault_results.is_file():
        parser.error(f"{args.fault_results} not found. Run src/run_eval.py first.")
    readings = load_health_readings(args.health_dir)
    if not readings:
        parser.error(f"No health_*.jsonl files found in {args.health_dir}")

    fault_results = pd.read_csv(args.fault_results)
    summary, turbine_table = build_summary(fault_results, readings)
    summary.to_csv(args.output, index=False)
    turbine_table.to_csv(args.turbine_output, index=False)

    print(summary.to_string(index=False))
    print()
    print(turbine_table.to_string(index=False))
    print(f"\nSaved {args.output} and {args.turbine_output}")


if __name__ == "__main__":
    main()
