"""Full eval of all models + health levels (SCRUM-67).

One command builds the whole scorecard:

    python src/full_eval.py

By default it uses datasets 0, 10 and 25 (the ones with locked LightGBM
models). Any other datasets can be given, for example:

    python src/full_eval.py --datasets 0 3 10 13 25 40 72

What it does, step by step:

1. Load each dataset.
   - Readings come from ``Data/cln/<n>_cln.csv`` (one row per 10 minutes).
     We use ``row_id``, ``timestamp``, ``split`` and the part temperatures.
     ``split`` is ``train`` (the year models learn from) or ``prediction``
     (the locked test period that models never learn from).
   - Model inputs come from ``Data/processed/features_<n>.parquet``. If that
     file is missing or out of date it is built with ``upkeep.features``.
   - The fault start comes from ``Data/event_info.csv``: ``event_label`` says
     ``anomaly`` (a fault) or ``normal``, and ``event_start_id`` is the
     ``row_id`` where the fault starts.

2. Train the baseline and linear models on the ``train`` rows only, and
   write their predictions to ``predictions/<model>_<sensor>_<n>.csv``
   (same format as the LightGBM files). LightGBM is NEVER retrained here:
   its locked predictions in ``predictions/`` are used as they are.

3. Model accuracy: MAE, RMSE and bias on the ``prediction`` rows, before
   and after the fault starts.

4. Isolation Forest: are its anomaly scores higher in the days just before a
   fault than in healthy time? (``predictions/iforest_<n>.csv``)

5. Health levels, for every model that has saved models in ``models_saved/``:
   noise levels -> replay -> warnings before faults -> false reds -> how
   much time is spent green, yellow and red.

6. Write the tables and ``SCORECARD.md`` to ``eval/scorecard/``.

Nothing here touches the locked LightGBM models or their noise files unless
``--recalibrate-noise`` is given.
"""
import argparse
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import warning_summary
from upkeep.fault_eval import evaluate_faults
from upkeep.features import make_features
from upkeep.health.levels import UNTUNED_PLACEHOLDER_CONFIG
from upkeep.health.noise import METHOD as NOISE_METHOD
from upkeep.health.noise import calibrate_part, write_noise_file
from upkeep.health.score import noise_path
from upkeep.ids import format_dataset_id
from upkeep.models.baseline_rule import FixedLimitBaseline
from upkeep.models.linear_nbm import LinearNormalModel
from upkeep.parts import PART_SENSORS, PARTS
from upkeep.paths import PROJECT_ROOT, data_dir, models_dir
from upkeep.scorecard import (
    FAULT, HEALTHY, WARNING_WINDOW, colour_mix, error_stats, is_in_scope,
    label_periods, markdown_table, roc_auc,
)
from upkeep.stream import replay
from upkeep.stream.model_store import ModelStore

DEFAULT_DATASETS = ["0", "10", "25"]
ALL_MODELS = ("baseline", "linear", "lgbm")

# Models this script is allowed to train. LightGBM is locked (DECISIONS.md,
# Nov 24), so it is only ever loaded, never trained here.
TRAINABLE = {"baseline": FixedLimitBaseline, "linear": LinearNormalModel}

# The same inputs the LightGBM models use (train_lgbm_*.py). Each part also
# gets its own "temperature 1 hour ago" feature, added in features_for().
BASE_FEATURES = [
    "wind_speed_avg", "grid_power_avg", "ambient_temp", "gust_factor", "turbulence",
    "wind_jump", "gusts_last_24h", "gusts_last_7d", "hour_of_day",
]

TARGET_MAE_C = 2.0  # the project's accuracy target

log = logging.getLogger("full_eval")


def features_for(target):
    """Model inputs for one part's temperature."""
    if target == "gearbox_bearing_temp":
        return BASE_FEATURES + ["temp_1h_ago"]
    return BASE_FEATURES + [f"{target}_1h_ago"]


def all_feature_columns():
    columns = set(BASE_FEATURES)
    for part in PARTS:
        columns.update(features_for(PART_SENSORS[part]))
    return sorted(columns)


# ---------------------------------------------------------------- step 1: load


def load_dataset(number, root):
    """Readings from the cleaned CSV, with the model input features added."""
    readings = pd.read_csv(root / "cln" / f"{number}_cln.csv", sep=";", parse_dates=["timestamp"])
    readings = readings.sort_values("timestamp", kind="stable").reset_index(drop=True)

    feature_path = root / "processed" / f"features_{number}.parquet"
    features = pd.read_parquet(feature_path) if feature_path.is_file() else None
    if features is None or any(c not in features.columns for c in all_feature_columns()):
        print(f"  Building {feature_path.name} (missing or out of date)")
        features = make_features(readings)
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        features.to_parquet(feature_path, index=False)

    # Only add the feature columns the readings do not already have.
    extra = [c for c in features.columns if c not in readings.columns]
    return readings.merge(features[["row_id"] + extra], on="row_id", how="left", validate="one_to_one")


def load_fault_starts(root, datasets, data):
    """``{dataset: fault start timestamp or None}`` from Data/event_info.csv."""
    events = pd.read_csv(root / "event_info.csv", sep=";").set_index("event_id")
    starts = {}
    for number in datasets:
        event = events.loc[int(number)] if int(number) in events.index else None
        if event is None or str(event["event_label"]).strip().lower() != "anomaly":
            starts[number] = None
            continue
        # The fault's start row gives its time on the same timeline as the
        # readings (the same alignment src/upkeep/fault_eval.py uses).
        match = data[number].loc[data[number]["row_id"] == int(event["event_start_id"]), "timestamp"]
        if match.empty:
            raise ValueError(f"Dataset {number}: fault start row {event['event_start_id']} not in the readings")
        starts[number] = match.iloc[0]
    return starts


# ------------------------------------------------------- step 2: train + predict


def train_and_predict(model_name, number, data, models_root, predictions_dir):
    """Train one model type on the train rows and save its predictions."""
    for part in PARTS:
        target = PART_SENSORS[part]
        features = [] if model_name == "baseline" else features_for(target)

        # Only rows where the real temperature and every input are present.
        usable = data.dropna(subset=[target] + features)
        train = usable[usable["split"] == "train"]

        model = TRAINABLE[model_name]()
        model.fit(train[features], train[target])
        model.save(models_root / f"{model_name}_{part}_{number}.joblib")

        expected = np.asarray(model.predict(usable[features]), dtype="float64")
        pd.DataFrame({
            "reading_id": usable["row_id"].to_numpy(),
            "split": usable["split"].to_numpy(),
            "actual": usable[target].to_numpy(),
            "expected": expected,
            "residual": usable[target].to_numpy() - expected,
        }).to_csv(predictions_dir / f"{model_name}_{target}_{number}.csv", index=False)


# ------------------------------------------------------- step 3: model accuracy


def test_rows(prediction_file, data, fault_start, window):
    """Held-out rows of a predictions CSV, with their timestamp and period."""
    predictions = pd.read_csv(prediction_file)
    readings = data[["row_id", "timestamp", "split"]].rename(columns={"split": "reading_split"})
    merged = predictions.merge(readings, left_on="reading_id", right_on="row_id", validate="one_to_one")
    test = merged[merged["reading_split"] == "prediction"].copy()
    test["period"] = label_periods(test["timestamp"], fault_start, window)
    return test


def model_accuracy(models, datasets, data, fault_starts, predictions_dir, window):
    rows = []
    pooled = {}
    for model_name in models:
        for part in PARTS:
            target = PART_SENSORS[part]
            for number in datasets:
                path = predictions_dir / f"{model_name}_{target}_{number}.csv"
                base = {"model": model_name, "part": part, "dataset": format_dataset_id(number)}
                if not path.is_file():
                    rows.append({**base, "period": "before_fault", **error_stats([]),
                                 "status": "missing_predictions"})
                    continue
                test = test_rows(path, data[number], fault_starts[number], window)
                pooled.setdefault((model_name, part), []).append(test)
                rows += accuracy_rows(base, test)
            if (model_name, part) in pooled:
                all_test = pd.concat(pooled[(model_name, part)], ignore_index=True)
                rows += accuracy_rows({"model": model_name, "part": part, "dataset": "all"}, all_test)

    table = pd.DataFrame(rows)
    before = table["period"] == "before_fault"
    table["meets_2c_target"] = None
    table.loc[before & table["mae_c"].notna(), "meets_2c_target"] = table["mae_c"] < TARGET_MAE_C
    return table


def accuracy_rows(base, test):
    """Error before the fault (normal running) and after it starts."""
    before = test[test["period"] != FAULT]
    after = test[test["period"] == FAULT]
    return [
        {**base, "period": "before_fault", **error_stats(before["residual"]), "status": "ok"},
        {**base, "period": "after_fault_start", **error_stats(after["residual"]), "status": "ok"},
    ]


# ---------------------------------------------------- step 4: Isolation Forest


def iforest_separation(datasets, data, fault_starts, predictions_dir, window):
    rows = []
    pooled = []
    for number in datasets:
        path = predictions_dir / f"iforest_{number}.csv"
        if not path.is_file():
            rows.append({"dataset": format_dataset_id(number), "status": "missing_predictions"})
            continue
        test = test_rows(path, data[number], fault_starts[number], window)
        pooled.append(test)
        rows.append({"dataset": format_dataset_id(number), **iforest_row(test), "status": "ok"})
    if pooled:
        rows.append({"dataset": "all", **iforest_row(pd.concat(pooled, ignore_index=True)), "status": "ok"})
    return pd.DataFrame(rows)


def iforest_row(test):
    row = {}
    for period in (HEALTHY, WARNING_WINDOW, FAULT):
        scores = test.loc[test["period"] == period, "anomaly_score"].dropna()
        row[f"{period}_readings"] = int(len(scores))
        row[f"{period}_mean_score"] = float(scores.mean()) if len(scores) else None
    # AUC: warning window (positive) against healthy time (negative).
    compare = test[test["period"].isin([HEALTHY, WARNING_WINDOW])]
    row["auc_warning_vs_healthy"] = roc_auc(compare["period"] == WARNING_WINDOW, compare["anomaly_score"])
    return row


# ------------------------------------------------------- step 5: health levels


def missing_model_files(model_name, datasets, models_root):
    store = ModelStore(model_name, models_root=models_root)
    return [f"{model_name}_{part}_{number}.joblib" for number in datasets for part in PARTS
            if store.model_path(number, part) is None]


def ensure_noise(model_name, number, data, models_root, recalibrate):
    """Write the noise levels the health colours need, unless they already exist."""
    path = noise_path(number, model_name, models_root)
    if path.is_file() and not recalibrate:
        print(f"  Using existing {path.name}")
        return
    store = ModelStore(model_name, models_root=models_root)
    levels, details = {}, {}
    for part in PARTS:
        model = store.get(number, part)
        features = list(getattr(model, "features", None) or [])
        info = calibrate_part(data.dropna(subset=features), part, model)
        levels[part] = info["noise"]
        details[part] = info
    meta = {"dataset_id": format_dataset_id(number), "model": model_name, "method": NOISE_METHOD,
            "status": "T-16 proposed; not validated", "parts": details}
    write_noise_file(number, levels, meta, model_name, models_root)
    print(f"  Wrote {path.name}")


def write_replay_inputs(datasets, data, seed_dir, notes):
    """Readings + features in the format the replay reads (one Parquet per dataset).

    The replay refuses a file where two readings share a timestamp. Some
    cleaned files have a few of these in their train rows. The replay only
    scores the held-out rows, so duplicate train rows are left out of the
    replay input (the models were already trained above). Duplicates in the
    held-out rows stop the run, because they would change the results.
    """
    seed_dir.mkdir(parents=True, exist_ok=True)
    for number in datasets:
        frame = data[number]
        duplicated = frame["timestamp"].duplicated(keep=False)
        if (duplicated & (frame["split"] == "prediction")).any():
            raise ValueError(f"Dataset {number} has duplicate timestamps in its held-out rows")
        if duplicated.any():
            frame = frame[~duplicated]
            notes.append(f"{format_dataset_id(number)}: {int(duplicated.sum())} train rows share a timestamp "
                         "with another row; left out of the replay input only (data cleaning issue).")
        frame.to_parquet(seed_dir / f"{number}.parquet", index=False)


def health_levels(model_name, datasets, data, models_root, live_dir, window_days, recalibrate):
    """Replay the held-out rows and measure the warnings for one model type."""
    # Baseline and linear were just retrained, so their noise is always redone.
    # LightGBM's existing noise files are kept unless --recalibrate-noise is given.
    redo_noise = recalibrate or model_name in TRAINABLE
    for number in datasets:
        ensure_noise(model_name, number, data[number], models_root, redo_noise)

    health_dir = live_dir / model_name
    replay.main(["--datasets", *datasets, "--mode", "evaluation", "--model", model_name,
                 "--seed-dir", str(live_dir / "replay_inputs"), "--output-dir", str(health_dir),
                 "--models-root", str(models_root), "--untuned-placeholder-config"])

    wanted = {format_dataset_id(n) for n in datasets}
    faults = evaluate_faults(data_dir(), health_dir, pd.Timedelta(days=window_days))
    faults = faults[faults["dataset_id"].isin(wanted)].reset_index(drop=True)
    faults.insert(3, "in_scope", faults["fault_type"].map(is_in_scope))

    readings = [r for r in warning_summary.load_health_readings(health_dir) if r["dataset_id"] in wanted]
    summary = health_summary_row(model_name, faults, readings, window_days)
    mix = colour_mix(readings, window_days)
    mix.insert(0, "model", model_name)
    faults.insert(0, "model", model_name)
    return summary, faults, mix


def health_summary_row(model_name, faults, readings, window_days):
    all_faults = warning_summary.summarize_faults(faults)
    in_scope = warning_summary.summarize_faults(faults[faults["in_scope"]])
    counts = warning_summary.false_red_table(warning_summary.count_false_reds(readings, window_days))
    everyone = counts.iloc[-1]
    return {
        "model": model_name,
        "faults_total": all_faults["faults_total"],
        "faults_judged": all_faults["faults_judged"],
        "faults_warned": all_faults["faults_warned"],
        "in_scope_faults_judged": in_scope["faults_judged"],
        "in_scope_faults_warned": in_scope["faults_warned"],
        "median_days_early": all_faults["median_days_early"],
        "false_red_episodes": everyone["false_red_episodes"],
        "healthy_turbine_months": everyone["healthy_turbine_months"],
        "false_reds_per_turbine_month": everyone["false_reds_per_turbine_month"],
    }


# ------------------------------------------------------------ step 6: scorecard


def write_scorecard(path, datasets, models, window_days, accuracy, iforest, health, faults, mix, notes):
    config = UNTUNED_PLACEHOLDER_CONFIG
    pooled = accuracy[(accuracy["dataset"] == "all") & (accuracy["period"] == "before_fault")]
    best = (pooled.dropna(subset=["mae_c"]).sort_values("mae_c").groupby("part", sort=False).head(1)
            .sort_values("part")[["part", "model", "mae_c", "readings"]])

    lines = [
        "# UpKeep scorecard: all models + health levels",
        "",
        f"Generated {date.today().isoformat()} by `python src/full_eval.py` (SCRUM-67).",
        "",
        f"- Datasets: {', '.join(format_dataset_id(n) for n in datasets)}",
        f"- Models: {', '.join(models)} (plus Isolation Forest)",
        "- Only the held-out `prediction` rows are scored. Models never trained on them.",
        f"- Warning window: {window_days:g} days before each fault.",
        f"- Health thresholds: UNTUNED placeholder (yellow at z >= {config.yellow_z:g}, "
        f"red at z >= {config.red_z:g}, held for {config.persistence_hours:g} h).",
        "",
        "## Headline: most accurate model per part (before the fault)",
        "",
        f"Lower MAE is better. Target: under {TARGET_MAE_C:g} deg C.",
        "",
        markdown_table(best),
        "",
        "## 1. Model accuracy (deg C)",
        "",
        "`before_fault` = normal running, which is what the models should predict well.",
        "`after_fault_start` = the fault has begun; a bigger error here is expected and useful.",
        "",
        markdown_table(accuracy.drop(columns=["status"])),
        "",
        "## 2. Isolation Forest: higher scores before faults?",
        "",
        "AUC compares the warning window with healthy time: 0.5 = coin flip, 1.0 = perfect.",
        "It is blank when one of the two groups has no readings.",
        "",
        markdown_table(iforest),
        "",
        "## 3. Health levels (green / yellow / red)",
        "",
        "In-scope faults are gearbox and generator bearing faults, which the temperature models",
        "are built to catch. False reds are red episodes (reds under 12 h apart count once) that",
        "start in healthy time.",
        "",
        markdown_table(health),
        "",
        "### Each fault",
        "",
        markdown_table(faults[["model", "dataset_id", "fault_type", "in_scope", "eligible_readings",
                               "scored_readings", "warning_detected", "first_warning_health",
                               "lead_time_hours", "status"]] if not faults.empty else faults),
        "",
        "### Share of time in each colour (%)",
        "",
        markdown_table(mix, digits=2),
        "",
        "## Notes and limits",
        "",
    ]
    lines += [f"- {note}" for note in notes]
    lines += [
        "- The linear model cannot use readings with a missing input, so it scores fewer readings",
        "  than LightGBM (compare the `readings` column). The baseline uses no inputs at all.",
        "- The Isolation Forest AUC for `all` compares readings from different turbines, because the",
        "  healthy time and the warning windows come from different datasets.",
    ]
    lines += [
        "- The held-out period is short (about 1 to 3 weeks per dataset), and for fault datasets it",
        "  often starts less than the warning window before the fault, so check the coverage columns.",
        "- With few faults, every count here is a very small sample.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------------ main


def main(argv=None):
    parser = argparse.ArgumentParser(description="Full eval of all models + health levels (SCRUM-67).")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS,
                        help="dataset numbers, e.g. 0 10 25 (default: 0 10 25)")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS),
                        help="temperature models to evaluate (default: all)")
    parser.add_argument("--window-days", type=float, default=7.0,
                        help="days before each fault that count as the warning window (default: 7)")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "eval" / "scorecard",
                        help="where the scorecard tables and SCORECARD.md go")
    parser.add_argument("--models-root", type=Path, default=models_dir(),
                        help="folder with the saved models (default: models_saved/)")
    parser.add_argument("--skip-health", action="store_true",
                        help="only score model accuracy (no replay)")
    parser.add_argument("--recalibrate-noise", action="store_true",
                        help="also rewrite LightGBM noise files that already exist")
    args = parser.parse_args(argv)
    if args.window_days <= 0:
        parser.error("--window-days must be positive")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    datasets = [str(int(str(n).replace("A-", ""))) for n in args.datasets]
    if len(set(datasets)) != len(datasets):
        parser.error("Each dataset may be given only once")
    models = list(dict.fromkeys(args.models))
    window = pd.Timedelta(days=args.window_days)
    root = data_dir()
    predictions_dir = PROJECT_ROOT / "predictions"
    live_dir = root / "live" / "full_eval"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.models_root.mkdir(parents=True, exist_ok=True)
    notes = []

    print("Step 1: loading datasets")
    data = {number: load_dataset(number, root) for number in datasets}
    fault_starts = load_fault_starts(root, datasets, data)

    print("Step 2: training baseline and linear models (LightGBM stays locked)")
    for model_name in models:
        if model_name in TRAINABLE:
            for number in datasets:
                train_and_predict(model_name, number, data[number], args.models_root, predictions_dir)

    print("Step 3: model accuracy")
    accuracy = model_accuracy(models, datasets, data, fault_starts, predictions_dir, window)
    missing = accuracy[accuracy["status"] == "missing_predictions"]
    for row in missing.itertuples():
        notes.append(f"No predictions for {row.model} / {row.part} / {row.dataset}: not scored.")

    print("Step 4: Isolation Forest")
    iforest = iforest_separation(datasets, data, fault_starts, predictions_dir, window)
    for row in iforest[iforest["status"] == "missing_predictions"].itertuples():
        notes.append(f"No Isolation Forest predictions for {row.dataset}: not scored.")

    health_rows, fault_tables, mix_tables = [], [], []
    if args.skip_health:
        notes.append("Health levels were skipped (--skip-health).")
    else:
        print("Step 5: health levels")
        write_replay_inputs(datasets, data, live_dir / "replay_inputs", notes)
        for model_name in models:
            missing_files = missing_model_files(model_name, datasets, args.models_root)
            if missing_files:
                notes.append(f"Health levels skipped for {model_name}: {len(missing_files)} saved model(s) "
                             f"missing in {args.models_root.name}/ (e.g. {missing_files[0]}).")
                print(f"  Skipping {model_name}: saved models missing")
                continue
            print(f"  Replaying with {model_name}")
            summary, faults, mix = health_levels(model_name, datasets, data, args.models_root, live_dir,
                                                 args.window_days, args.recalibrate_noise)
            health_rows.append(summary)
            fault_tables.append(faults)
            mix_tables.append(mix)

    health = pd.DataFrame(health_rows)
    faults = pd.concat(fault_tables, ignore_index=True) if fault_tables else pd.DataFrame()
    mix = pd.concat(mix_tables, ignore_index=True) if mix_tables else pd.DataFrame()

    print("Step 6: writing the scorecard")
    accuracy.to_csv(args.out_dir / "model_accuracy.csv", index=False)
    iforest.to_csv(args.out_dir / "iforest_separation.csv", index=False)
    health.to_csv(args.out_dir / "health_summary.csv", index=False)
    faults.to_csv(args.out_dir / "health_faults.csv", index=False)
    mix.to_csv(args.out_dir / "health_colour_mix.csv", index=False)
    write_scorecard(args.out_dir / "SCORECARD.md", datasets, models, args.window_days,
                    accuracy, iforest, health, faults, mix, notes)
    print(f"Saved the scorecard to {args.out_dir}")
    for note in notes:
        print(f"Note: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
