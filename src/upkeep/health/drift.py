"""Synthetic drift detection sensitivity for SCRUM-46 (Phase 3).

Injects overheating ramps into copies of healthy evaluation rows and measures
how quickly a given :class:`HealthConfig` turns yellow/red. No thresholds are
chosen here (Phase 4); ``anomaly_score`` is never used (L-03).

Approved scenario set
---------------------
- Ramps of 0.25, 0.5, 1 and 2 degC/day, on each part alone, and on all three
  parts at half the rate: 16 scenarios.
- Ramps last 14 days; detection is reported within 3, 7 and 14 days.
- Onsets: fixed-seed random timestamps among each dataset's threshold rows in
  blocks 2-6, at least ``WARMUP_DAYS`` after the first evaluation reading and
  at least 14 days before the last. The same onsets are used for every
  scenario (paired comparison).

How a drifted copy is scored
----------------------------
- ``drift(t) = rate * days_since_onset`` (0 before onset) is added to the
  part's actual temperature.
- The part's own 1-hour lag feature (``temp_1h_ago`` for the gearbox,
  ``<part>_temp_1h_ago`` for the generators) is the same sensor one hour
  earlier, so ``drift(t - 1 h)`` is added to it wherever it is defined. Other
  features are untouched (no model uses another part's temperature).
- The copy is predicted by the SAME fold model that scored that block in
  :mod:`upkeep.health.folds` and divided by that block's noise level, so only
  the injected drift differs from the healthy replay.
- The copy and the untouched baseline are both replayed with the existing
  :class:`PersistenceTracker` from ``onset - WARMUP_DAYS`` (warm-up longer
  than any persistence window). A detection is the first reading at or after
  onset where the copy is at the level (yellow-or-red, or red) **and the
  baseline is not**, so a pre-existing false alarm is never credited as a
  detection. Missing features still give no residual (L-07).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from upkeep.health import alarms, folds, validation
from upkeep.health.levels import HealthConfig, VALIDATED_CONFIG
from upkeep.ids import dataset_number, format_dataset_id
from upkeep.parts import PART_SENSORS, PARTS

RATES = (0.25, 0.5, 1.0, 2.0)          # degC/day
RAMP_DAYS = 14.0
HORIZONS_DAYS = (3, 7, 14)
WARMUP_DAYS = 1.0
ONSETS_PER_DATASET = 6
ONSET_SEED = 46
LAG_FEATURE = {"gearbox_bearing": "temp_1h_ago",
               "generator_bearing_1": "generator_bearing_1_temp_1h_ago",
               "generator_bearing_2": "generator_bearing_2_temp_1h_ago"}
RECORD_SCHEMA = "upkeep.health.drift/phase3-report/1"


@dataclass(frozen=True)
class Scenario:
    name: str
    rate: float                      # nominal rate (degC/day)
    parts: Tuple[str, ...]
    per_part_rate: float             # rate actually added to each listed part


def scenarios(rates: Sequence[float] = RATES) -> List[Scenario]:
    out = []
    for rate in rates:
        for part in PARTS:
            out.append(Scenario(f"{part}@{rate:g}", rate, (part,), rate))
        out.append(Scenario(f"all_parts_half@{rate:g}", rate, tuple(PARTS), rate / 2))
    return out


def drift_amount(timestamps, onset, per_part_rate: float) -> np.ndarray:
    days = (pd.to_datetime(pd.Series(timestamps)) - pd.Timestamp(onset)).dt.total_seconds().to_numpy() / 86400
    return per_part_rate * np.clip(days, 0, None)


def choose_onsets(rows: pd.DataFrame, n: int = ONSETS_PER_DATASET, seed: int = ONSET_SEED,
                  ramp_days: float = RAMP_DAYS, warmup_days: float = WARMUP_DAYS) -> List[pd.Timestamp]:
    """Deterministic onsets among one dataset's threshold rows in blocks 2-6."""
    ev = rows[rows["block"] >= 2]
    if ev.empty:
        return []
    ts = pd.to_datetime(ev["timestamp"])
    lo = ts.min() + pd.Timedelta(days=warmup_days)
    hi = ts.max() - pd.Timedelta(days=ramp_days)
    cand = np.sort(pd.to_datetime(ev.loc[ev["threshold_use"] & ts.between(lo, hi), "timestamp"]).unique())
    if len(cand) == 0:
        return []
    rng = np.random.default_rng([seed, dataset_number(rows["dataset_id"].iloc[0])])
    pick = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
    return [pd.Timestamp(cand[i]) for i in sorted(pick)]


def _detection_days(injected: pd.DataFrame, baseline: pd.DataFrame, onset: pd.Timestamp, level: str) -> Optional[float]:
    states = alarms.LEVELS[level]
    after = pd.to_datetime(injected["timestamp"]) >= onset
    hit = after & injected["health"].isin(states) & ~baseline["health"].isin(states)
    if not hit.any():
        return None
    first = pd.Timestamp(injected.loc[hit, "timestamp"].iloc[0])
    return (first - onset).total_seconds() / 86400


def inject_window(window: pd.DataFrame, frame: pd.DataFrame, models: Mapping, scenario: Scenario,
                  onset: pd.Timestamp) -> pd.DataFrame:
    """Copy of ``window`` (fold-table rows) with z recomputed for the drifted parts."""
    out = window.copy()
    feats = frame.set_index("row_id").loc[window["row_id"]]
    feats.index = window.index
    ts = pd.to_datetime(window["timestamp"])
    for part in scenario.parts:
        target, features, lag = PART_SENSORS[part], folds.DOCUMENTED_FEATURES[part], LAG_FEATURE[part]
        X = feats[features].copy()
        X[lag] = X[lag] + drift_amount(ts - pd.Timedelta(hours=1), onset, scenario.per_part_rate)
        actual = feats[target].to_numpy(dtype="float64") + drift_amount(ts, onset, scenario.per_part_rate)
        residual = np.full(len(window), np.nan)
        usable = X.notna().all(axis=1).to_numpy() & np.isfinite(actual)
        for block in sorted(window["block"].unique()):
            model = models.get((part, int(block)))
            sel = usable & (window["block"] == block).to_numpy()
            if model is None or not sel.any():
                continue
            residual[sel] = actual[sel] - np.asarray(model.predict(X.loc[sel, features]), dtype="float64")
        out[f"z_{part}"] = residual / window[f"noise_{part}"].to_numpy(dtype="float64")
    return out


def dataset_drift(rows: pd.DataFrame, capture: Mapping, config: HealthConfig, *,
                  scenario_list: Optional[Sequence[Scenario]] = None, n_onsets: int = ONSETS_PER_DATASET,
                  seed: int = ONSET_SEED) -> List[dict]:
    """One result per (onset, scenario) for one dataset."""
    scenario_list = list(scenario_list or scenarios())
    ev = rows[rows["block"] >= 2].sort_values(["timestamp", "row_id"], kind="stable").reset_index(drop=True)
    results = []
    for onset in choose_onsets(rows, n_onsets, seed):
        ts = pd.to_datetime(ev["timestamp"])
        window = ev[(ts >= onset - pd.Timedelta(days=WARMUP_DAYS)) & (ts <= onset + pd.Timedelta(days=RAMP_DAYS))]
        window = window.reset_index(drop=True)
        base = alarms.replay_health(window, config)
        baseline_alert_at_onset = bool(base.loc[pd.to_datetime(base["timestamp"]) >= onset, "health"]
                                       .head(1).isin(alarms.LEVELS["alert"]).any())
        for sc in scenario_list:
            injected = alarms.replay_health(inject_window(window, capture["frame"], capture["models"], sc, onset), config)
            results.append({
                "dataset_id": rows["dataset_id"].iloc[0], "turbine_id": rows["turbine_id"].iloc[0],
                "onset": onset.strftime("%Y-%m-%dT%H:%M:%S"), "scenario": sc.name, "rate": sc.rate,
                "parts": "+".join(sc.parts), "per_part_rate": sc.per_part_rate,
                "baseline_alert_at_onset": baseline_alert_at_onset,
                "days_to_alert": _detection_days(injected, base, onset, "alert"),
                "days_to_red": _detection_days(injected, base, onset, "red"),
            })
    return results


def summarise(results: pd.DataFrame, horizons: Sequence[int] = HORIZONS_DAYS) -> dict:
    """Detection rates at fixed horizons per scenario (undetected = not within the horizon)."""
    out = {}
    for name, g in results.groupby("scenario", sort=False):
        entry = {"n_onsets": int(len(g)), "rate": float(g["rate"].iloc[0]), "parts": g["parts"].iloc[0],
                 "turbines": sorted(g["turbine_id"].unique())}
        for level in ("alert", "red"):
            days = g[f"days_to_{level}"]
            entry[level] = {f"within_{h}d": round(float((days <= h).mean()), 4) for h in horizons}
        out[name] = entry
    return out


def run_phase3(dataset_ids=None, *, root: Optional[Path] = None, config: HealthConfig,
               n_onsets: int = ONSETS_PER_DATASET, seed: int = ONSET_SEED,
               model_factory=folds.default_model_factory,
               anomaly_factory=folds.default_anomaly_factory) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Re-run the Phase 2 folds (keeping each fold's model in memory), then count
    false alarms and measure drift detection for ``config``.

    Returns ``(fold_table, drift_results, report)``.
    """
    assessed, split_record = validation.build_validation_split(root=root)
    available = sorted(assessed["dataset_id"].unique(), key=dataset_number)
    ids = [format_dataset_id(d) for d in (dataset_ids if dataset_ids is not None else available)]
    tables, drift_rows = [], []
    for dataset_id in sorted(ids, key=dataset_number):
        capture: Dict = {}
        rows, _ = folds.run_dataset(dataset_id, assessed, folds.read_training_rows(dataset_id, root),
                                    model_factory=model_factory, anomaly_factory=anomaly_factory, capture=capture)
        tables.append(rows)
        if len(rows):
            drift_rows.extend(dataset_drift(rows, capture, config, n_onsets=n_onsets, seed=seed))
    table = pd.concat(tables, ignore_index=True)
    turbines = assessed.loc[assessed["dataset_id"].isin(ids), "turbine_id"].unique()
    drift_results = pd.DataFrame(drift_rows)
    report = {
        "schema": RECORD_SCHEMA,
        "validated": False,
        "config_note": "thresholds are an input here; none are selected in Phase 3",
        "validation_split_sha256": split_record["record_sha256"],
        "fold_table_sha256": folds._table_hash(table),
        "false_alarms": alarms.false_alarm_report(table, config, turbines=turbines),
        "drift": {
            "scenarios": [sc.__dict__ for sc in scenarios()],
            "ramp_days": RAMP_DAYS, "horizons_days": list(HORIZONS_DAYS), "warmup_days": WARMUP_DAYS,
            "onsets_per_dataset": n_onsets, "onset_seed": seed,
            "n_results": int(len(drift_results)),
            "onsets_with_baseline_alert": (int(drift_results.drop_duplicates(["dataset_id", "onset"])
                                               ["baseline_alert_at_onset"].sum()) if len(drift_results) else 0),
            "summary": summarise(drift_results) if len(drift_results) else {},
        },
    }
    return table, drift_results, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SCRUM-46 Phase 3: false-alarm counts and drift sensitivity.",
                                     allow_abbrev=False)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--onsets", type=int, default=ONSETS_PER_DATASET)
    parser.add_argument("--untuned-placeholder-config", action="store_true",
                        help="deprecated, no effect: VALIDATED_CONFIG is always evaluated")
    args = parser.parse_args(argv)
    table, drift_results, report = run_phase3(args.datasets, root=args.data_dir, config=VALIDATED_CONFIG,
                                              n_onsets=args.onsets)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    drift_results.to_csv(args.output_dir / "drift_results.csv", index=False)
    (args.output_dir / "phase3_report.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    fa = report["false_alarms"]
    print(json.dumps({"output_dir": str(args.output_dir), "fold_table_sha256": report["fold_table_sha256"],
                      "pooled": {k: {x: v[x] for x in ("episodes", "turbine_months", "rate", "ci95", "upper95_one_sided")}
                                 for k, v in fa["pooled"].items()},
                      "not_evaluable_turbines": fa["not_evaluable_turbines"]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
