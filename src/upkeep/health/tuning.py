"""Threshold selection on validation data for SCRUM-46 (Phase 4).

Chooses ``yellow_z``, ``red_z`` and ``persistence_hours`` from out-of-sample
validation results only (:mod:`upkeep.health.folds`), using the approved
budgets, objective and leave-one-turbine-out (LOTO) procedure. Locked test
periods are never read. ``anomaly_score`` is not used (L-03; policy P0).
Nothing is wired into live scoring here (Phase 6): the result is a JSON config
plus a report.

Grid
----
``yellow_z`` 2.00-5.00 in steps of 0.25; ``red_z = yellow_z + {1.0, 1.5, ...,
4.0}``; ``persistence_hours`` in {2, 3, 4, 6, 8, 12}. ``max_gap_minutes`` is
held at the existing 60 (not part of the approved grid). 546 configurations.

Constraints (approved budgets; per turbine-month of alert-capable exposure)
---------------------------------------------------------------------------
- pooled false-red episode rate (point) <= 0.5, and its exact one-sided 95%
  upper bound <= 1.0;
- worst single turbine's false-red rate (point) <= 1.0;
- pooled false yellow-or-red episode rate (point) <= 2.0.

Objective and tie-breaks
------------------------
Maximise the share of synthetic drifts (all 16 approved scenarios, every onset)
reaching red within 14 days; then the share reaching yellow-or-red within
7 days; then longer persistence, higher ``red_z``, higher ``yellow_z`` (the
more conservative setting wins a full tie).

LOTO
----
For each turbine (including ones with no exposure), the configuration is
selected on the OTHER evaluable turbines and then scored on the held-out one.
Pooled held-out results are the generalisation estimate. The final
configuration is selected on all evaluable turbines with the same rule. A
turbine with zero exposure is kept in the loop and reported as not
evaluable; it never contributes evidence.

Efficiency (same results as Phase 3)
------------------------------------
Persistence depends only on ``persistence_hours`` (and ``max_gap_minutes``);
the colour is ``health_level(sustained_z)``. So the existing
:class:`PersistenceTracker` is run once per persistence value (via
:func:`upkeep.health.alarms.replay_health`), and every threshold is then a
cut of the recorded ``sustained_z``. Episode counts and drift detection days
are tabulated per (persistence, threshold), which makes each grid point a
lookup. Tests check this equals the Phase 3 code path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from upkeep.health import alarms, drift, folds, validation
from upkeep.health.levels import HealthConfig, VALIDATED_CONFIG
from upkeep.ids import dataset_number, format_dataset_id

YELLOW_GRID: Tuple[float, ...] = tuple(round(2.0 + 0.25 * i, 2) for i in range(13))
RED_OFFSETS: Tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
PERSISTENCE_GRID: Tuple[float, ...] = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
MAX_GAP_MINUTES = 60.0
BUDGET = {"red_point": 0.5, "red_upper95": 1.0, "red_worst_turbine": 1.0, "alert_point": 2.0}
OBJECTIVE_DAYS = 14
TIEBREAK_DAYS = 7
RECORD_SCHEMA = "upkeep.health.tuning/phase4-report/1"


def grid(yellow: Sequence[float] = YELLOW_GRID, offsets: Sequence[float] = RED_OFFSETS,
         persistence: Sequence[float] = PERSISTENCE_GRID) -> List[Tuple[float, float, float]]:
    return [(y, round(y + o, 2), p) for p in persistence for y in yellow for o in offsets]


def threshold_values(configs: Iterable[Tuple[float, float, float]]) -> Tuple[float, ...]:
    return tuple(sorted({c[0] for c in configs} | {c[1] for c in configs}))


def _sustain_config(persistence: float) -> HealthConfig:
    """Thresholds are irrelevant to sustained_z; only persistence and max gap matter."""
    return HealthConfig(yellow_z=1.0, red_z=2.0, persistence_hours=persistence, max_gap_minutes=MAX_GAP_MINUTES)


# ---- vectorised cuts of sustained_z (equal to the Phase 3 path) ------------------------------------

def counted_episodes(replayed: pd.DataFrame, threshold: float, merge_hours: float = alarms.MERGE_HOURS) -> int:
    """False-alarm episodes with ``sustained_z >= threshold`` (same rules as alarms.find_episodes)."""
    alert = (replayed["sustained_z"].to_numpy(dtype="float64") >= threshold)
    idx = np.flatnonzero(alert)
    if idx.size == 0:
        return 0
    t = pd.to_datetime(replayed["timestamp"]).to_numpy().astype("datetime64[ns]").astype("int64")[idx]
    starts = np.r_[True, np.diff(t) >= int(merge_hours * 3600e9)]
    return int(replayed["threshold_use"].to_numpy(dtype=bool)[idx[starts]].sum())


def detection_days_all(injected: pd.DataFrame, baseline: pd.DataFrame, onset: pd.Timestamp,
                       thresholds: Sequence[float]) -> np.ndarray:
    """Per threshold: days to the first reading at/after onset where the copy is at the level
    (``sustained_z >= threshold``) and the baseline is not; NaN if none (same rule as drift._detection_days)."""
    days = ((pd.to_datetime(injected["timestamp"]) - onset).dt.total_seconds() / 86400).to_numpy()
    after = days >= 0
    inj = injected["sustained_z"].to_numpy(dtype="float64")
    base = baseline["sustained_z"].to_numpy(dtype="float64")
    out = np.full(len(thresholds), np.nan)
    for i, thr in enumerate(thresholds):
        hit = after & (inj >= thr) & ~(base >= thr)
        if hit.any():
            out[i] = days[np.argmax(hit)]
    return out


def detection_days(injected: pd.DataFrame, baseline: pd.DataFrame, onset: pd.Timestamp, threshold: float) -> float:
    return float(detection_days_all(injected, baseline, onset, [threshold])[0])


# ---- precomputation -------------------------------------------------------------------------------

@dataclass
class Cache:
    turbines: List[str]
    persistence: Tuple[float, ...]
    thresholds: Tuple[float, ...]
    exposure: Dict[float, Dict[str, int]] = field(default_factory=dict)            # alert-capable readings
    episodes: Dict[float, Dict[float, Dict[str, int]]] = field(default_factory=dict)
    drift_meta: Optional[pd.DataFrame] = None
    detection: Dict[float, Dict[float, np.ndarray]] = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)


def precompute(dataset_ids=None, *, root: Optional[Path] = None,
               persistence: Sequence[float] = PERSISTENCE_GRID, thresholds: Optional[Sequence[float]] = None,
               n_onsets: int = drift.ONSETS_PER_DATASET, seed: int = drift.ONSET_SEED,
               model_factory=folds.default_model_factory, anomaly_factory=folds.default_anomaly_factory) -> Cache:
    thresholds = tuple(thresholds if thresholds is not None else threshold_values(grid(persistence=persistence)))
    assessed, split_record = validation.build_validation_split(root=root)
    available = sorted(assessed["dataset_id"].unique(), key=dataset_number)
    ids = [format_dataset_id(d) for d in (dataset_ids if dataset_ids is not None else available)]
    turbines = sorted(assessed.loc[assessed["dataset_id"].isin(ids), "turbine_id"].unique())
    cache = Cache(turbines=turbines, persistence=tuple(persistence), thresholds=thresholds)
    for p in persistence:
        cache.exposure[p] = {t: 0 for t in turbines}
        cache.episodes[p] = {thr: {t: 0 for t in turbines} for thr in thresholds}
        cache.detection[p] = {thr: [] for thr in thresholds}
    meta, tables, skipped = [], [], 0
    scenario_list = drift.scenarios()
    for dataset_id in sorted(ids, key=dataset_number):
        capture: Dict = {}
        rows, _ = folds.run_dataset(dataset_id, assessed, folds.read_training_rows(dataset_id, root),
                                    model_factory=model_factory, anomaly_factory=anomaly_factory, capture=capture)
        tables.append(rows)
        if rows.empty:
            continue
        turbine = rows["turbine_id"].iloc[0]
        for p in persistence:
            rep = alarms.replay_health(rows, _sustain_config(p))
            if p == persistence[0]:
                skipped += int(rep["skipped_duplicate_timestamp"].sum())
            cache.exposure[p][turbine] += int((rep["threshold_use"] & rep["alert_capable"]).sum())
            for thr in thresholds:
                cache.episodes[p][thr][turbine] += counted_episodes(rep, thr)
        ev = rows[rows["block"] >= 2].sort_values(["timestamp", "row_id"], kind="stable").reset_index(drop=True)
        ts = pd.to_datetime(ev["timestamp"])
        for onset in drift.choose_onsets(rows, n_onsets, seed):
            window = ev[(ts >= onset - pd.Timedelta(days=drift.WARMUP_DAYS))
                        & (ts <= onset + pd.Timedelta(days=drift.RAMP_DAYS))].reset_index(drop=True)
            injected = {sc.name: drift.inject_window(window, capture["frame"], capture["models"], sc, onset)
                        for sc in scenario_list}
            for sc in scenario_list:
                meta.append({"dataset_id": dataset_id, "turbine_id": turbine, "onset": onset.strftime("%Y-%m-%dT%H:%M:%S"),
                             "scenario": sc.name, "rate": sc.rate, "parts": "+".join(sc.parts)})
            for p in persistence:
                cfg = _sustain_config(p)
                base = alarms.replay_health(window, cfg)
                for sc in scenario_list:
                    inj = alarms.replay_health(injected[sc.name], cfg)
                    for thr, d in zip(thresholds, detection_days_all(inj, base, onset, thresholds)):
                        cache.detection[p][thr].append(d)
    cache.drift_meta = pd.DataFrame(meta)
    for p in persistence:
        for thr in thresholds:
            cache.detection[p][thr] = np.asarray(cache.detection[p][thr], dtype="float64")
    table = pd.concat(tables, ignore_index=True)
    cache.provenance = {"validation_split_sha256": split_record["record_sha256"],
                        "fold_table_sha256": folds._table_hash(table), "datasets": ids,
                        "skipped_duplicate_timestamp_readings": skipped,
                        "onsets_per_dataset": n_onsets, "onset_seed": seed, "n_drift_results": len(meta),
                        "max_gap_minutes": MAX_GAP_MINUTES, "merge_hours": alarms.MERGE_HOURS}
    return cache


# ---- evaluation and selection -----------------------------------------------------------------------

def evaluate(cache: Cache, config: Tuple[float, float, float], turbines: Iterable[str]) -> dict:
    """False alarms and drift detection for one (yellow, red, persistence) on a set of turbines."""
    y, r, p = config
    turbines = sorted(turbines)
    per = {}
    for t in turbines:
        tm = alarms.turbine_months(cache.exposure[p].get(t, 0))
        per[t] = {"turbine_months": round(tm, 3),
                  "red": alarms.rate_summary(cache.episodes[p][r].get(t, 0), tm),
                  "alert": alarms.rate_summary(cache.episodes[p][y].get(t, 0), tm)}
    evaluable = [t for t in turbines if per[t]["red"]["evaluable"]]
    tm = sum(per[t]["turbine_months"] for t in evaluable)
    pooled = {lvl: alarms.rate_summary(sum(per[t][lvl]["episodes"] for t in evaluable), tm) for lvl in ("red", "alert")}
    sel = cache.drift_meta["turbine_id"].isin(turbines).to_numpy() if len(cache.drift_meta) else np.array([], bool)
    red_days, alert_days = cache.detection[p][r][sel], cache.detection[p][y][sel]
    detect = {"n": int(sel.sum()),
              "red_within_14d": float(np.mean(red_days <= OBJECTIVE_DAYS)) if sel.any() else None,
              "red_within_7d": float(np.mean(red_days <= 7)) if sel.any() else None,
              "alert_within_7d": float(np.mean(alert_days <= TIEBREAK_DAYS)) if sel.any() else None,
              "alert_within_14d": float(np.mean(alert_days <= 14)) if sel.any() else None}
    worst = max((per[t]["red"]["rate"] for t in evaluable), default=None)
    return {"config": {"yellow_z": y, "red_z": r, "persistence_hours": p}, "turbines": turbines,
            "evaluable_turbines": evaluable, "per_turbine": per, "pooled": pooled,
            "worst_turbine_red_rate": worst, "detection": detect}


def feasibility(result: dict, budget: Mapping[str, float] = BUDGET) -> Tuple[bool, List[str]]:
    reasons = []
    red, alert = result["pooled"]["red"], result["pooled"]["alert"]
    if not red["evaluable"]:
        return False, ["no evaluable exposure"]
    if red["rate"] > budget["red_point"]:
        reasons.append("pooled false-red rate > %.2f" % budget["red_point"])
    if red["upper95_one_sided"] > budget["red_upper95"]:
        reasons.append("pooled false-red 95%% upper bound > %.2f" % budget["red_upper95"])
    if result["worst_turbine_red_rate"] is not None and result["worst_turbine_red_rate"] > budget["red_worst_turbine"]:
        reasons.append("a turbine's false-red rate > %.2f" % budget["red_worst_turbine"])
    if alert["rate"] > budget["alert_point"]:
        reasons.append("pooled false yellow-or-red rate > %.2f" % budget["alert_point"])
    return not reasons, reasons


def _rank_key(result: dict):
    d, c = result["detection"], result["config"]
    return (-(d["red_within_14d"] or 0.0), -(d["alert_within_7d"] or 0.0),
            -c["persistence_hours"], -c["red_z"], -c["yellow_z"])


def select(cache: Cache, turbines: Iterable[str], configs: Optional[Sequence[Tuple[float, float, float]]] = None,
           budget: Mapping[str, float] = BUDGET) -> dict:
    """Best feasible configuration on ``turbines`` (approved objective and tie-breaks)."""
    configs = list(configs if configs is not None else grid(persistence=cache.persistence))
    turbines = sorted(turbines)
    feasible, n_infeasible = [], 0
    for cfg in configs:
        res = evaluate(cache, cfg, turbines)
        ok, _ = feasibility(res, budget)
        if ok:
            feasible.append(res)
        else:
            n_infeasible += 1
    feasible.sort(key=_rank_key)
    return {"turbines": turbines, "n_configs": len(configs), "n_feasible": len(feasible),
            "n_infeasible": n_infeasible, "chosen": feasible[0] if feasible else None,
            "runners_up": [f["config"] for f in feasible[1:4]]}


def _pool(results: Sequence[dict]) -> dict:
    """Pool held-out results (each turbine scored with the config chosen without it)."""
    ev = [r for r in results if r["evaluable_turbines"]]
    tm = sum(r["pooled"]["red"]["turbine_months"] for r in ev)
    out = {lvl: alarms.rate_summary(sum(r["pooled"][lvl]["episodes"] for r in ev), tm) for lvl in ("red", "alert")}
    out["worst_turbine_red_rate"] = max((r["pooled"]["red"]["rate"] for r in ev), default=None)
    n = sum(r["detection"]["n"] for r in ev)
    for key in ("red_within_14d", "red_within_7d", "alert_within_7d", "alert_within_14d"):
        out[key] = (sum(r["detection"][key] * r["detection"]["n"] for r in ev if r["detection"]["n"]) / n) if n else None
    out["pooled_over"] = [r["turbines"][0] for r in ev]
    return out


def loto(cache: Cache, configs=None, budget: Mapping[str, float] = BUDGET) -> dict:
    folds_out = []
    evaluable_all = [t for t in cache.turbines if any(cache.exposure[p].get(t, 0) > 0 for p in cache.persistence)]
    for held in cache.turbines:
        train = [t for t in evaluable_all if t != held]
        choice = select(cache, train, configs, budget)
        entry = {"held_out": held, "training_turbines": train, "n_feasible": choice["n_feasible"],
                 "chosen": choice["chosen"]["config"] if choice["chosen"] else None}
        if choice["chosen"] is None:
            entry["held_out_result"] = None
            entry["note"] = "no feasible configuration on the training turbines"
        else:
            c = choice["chosen"]["config"]
            res = evaluate(cache, (c["yellow_z"], c["red_z"], c["persistence_hours"]), [held])
            entry["held_out_result"] = res
            red = res["pooled"]["red"]
            entry["evaluable"] = red["evaluable"]
            entry["note"] = red["note"] if not red["evaluable"] else (
                "limited exposure: even 0 episodes gives a 95% upper bound above the 0.5 design rate"
                if red["upper95_if_zero_episodes"] > BUDGET["red_point"] else None)
        folds_out.append(entry)
    held_results = [f["held_out_result"] for f in folds_out if f.get("held_out_result")]
    pooled = _pool(held_results)
    ok, reasons = feasibility({"pooled": {"red": pooled["red"], "alert": pooled["alert"]},
                               "worst_turbine_red_rate": pooled["worst_turbine_red_rate"]}, budget)
    return {"folds": folds_out, "pooled_held_out": pooled,
            "held_out_meets_budgets": ok, "held_out_budget_failures": reasons,
            "not_evaluable_turbines": [f["held_out"] for f in folds_out if f.get("evaluable") is False]}


def _config_hash(cfg: Mapping) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def tune(cache: Cache, configs=None, budget: Mapping[str, float] = BUDGET) -> dict:
    evaluable = [t for t in cache.turbines if any(cache.exposure[p].get(t, 0) > 0 for p in cache.persistence)]
    final = select(cache, evaluable, configs, budget)
    loto_out = loto(cache, configs, budget)
    p0 = VALIDATED_CONFIG  # the pre-validation placeholder, now the delivered config
    placeholder = ((p0.yellow_z, p0.red_z, p0.persistence_hours)
                   if p0.persistence_hours in cache.persistence and {p0.yellow_z, p0.red_z} <= set(cache.thresholds)
                   else None)
    tuned = None
    if final["chosen"] is not None:
        c = final["chosen"]["config"]
        tuned = {"yellow_z": c["yellow_z"], "red_z": c["red_z"], "persistence_hours": c["persistence_hours"],
                 "max_gap_minutes": MAX_GAP_MINUTES}
        HealthConfig(**tuned)                                   # must be a valid config
    return {
        "schema": RECORD_SCHEMA,
        "status": "selected on SCRUM-46 rolling-origin validation only; NOT evaluated on locked test periods",
        "anomaly_score_used": False,
        "grid": {"yellow_z": list(YELLOW_GRID), "red_offsets": list(RED_OFFSETS),
                 "persistence_hours": list(cache.persistence), "max_gap_minutes_fixed": MAX_GAP_MINUTES,
                 "n_configs": final["n_configs"]},
        "budget": dict(budget),
        "objective": f"max share of synthetic drifts reaching red within {OBJECTIVE_DAYS} d",
        "tie_breaks": [f"share reaching yellow-or-red within {TIEBREAK_DAYS} d", "longer persistence",
                       "higher red_z", "higher yellow_z"],
        "provenance": cache.provenance,
        "turbines": cache.turbines,
        "evaluable_turbines": evaluable,
        "final_selection": final,
        "tuned_config": tuned,
        "tuned_config_sha256": _config_hash(tuned) if tuned else None,
        "loto": loto_out,
        "placeholder_check": evaluate(cache, placeholder, evaluable) if placeholder else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SCRUM-46 Phase 4: select thresholds on validation data.",
                                     allow_abbrev=False)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="where to write phase4_report.json and tuned_config.json (not models_saved/)")
    parser.add_argument("--onsets", type=int, default=drift.ONSETS_PER_DATASET)
    args = parser.parse_args(argv)
    cache = precompute(args.datasets, root=args.data_dir, n_onsets=args.onsets)
    report = tune(cache)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "phase4_report.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    if report["tuned_config"]:
        (args.output_dir / "tuned_config.json").write_text(json.dumps(
            {**report["tuned_config"], "status": report["status"], "provenance": report["provenance"],
             "tuned_config_sha256": report["tuned_config_sha256"]}, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    lo = report["loto"]
    print(json.dumps({"tuned_config": report["tuned_config"], "n_feasible": report["final_selection"]["n_feasible"],
                      "held_out_meets_budgets": lo["held_out_meets_budgets"],
                      "held_out_budget_failures": lo["held_out_budget_failures"],
                      "not_evaluable_turbines": lo["not_evaluable_turbines"],
                      "fold_table_sha256": report["provenance"]["fold_table_sha256"]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
