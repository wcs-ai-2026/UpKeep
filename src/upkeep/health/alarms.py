"""False-alarm episodes, exposure and uncertainty for SCRUM-46 (Phase 3).

Replays out-of-sample z-scores from :mod:`upkeep.health.folds` through the
existing :class:`upkeep.health.levels.PersistenceTracker` (unchanged) for a
given :class:`HealthConfig`, then counts false-alarm episodes on healthy
threshold rows. Nothing here chooses thresholds (Phase 4) or changes health
scoring; ``anomaly_score`` is never used (L-03).

Definitions (approved for SCRUM-46)
-----------------------------------
- **Replay.** Per dataset, the evaluation rows (blocks 2-6) are fed in time
  order, one tracker per dataset (L-12). Rows not in the fold table are gaps,
  handled by the tracker's ``max_gap_minutes`` rule. Readings whose timestamp
  occurs more than once in a dataset (the folded 2023-02-28 readings) cannot be
  ordered, so they are skipped and counted (the tracker requires strictly
  increasing time).
- **Episode.** Alert readings are red (``"red"``) or yellow-or-red
  (``"alert"``). Consecutive alert readings less than ``merge_hours`` (12 h)
  apart belong to one episode; a separation of ``merge_hours`` or more starts
  a new one. Time with no readings counts as separation.
- **Counted episode.** An episode counts as a false alarm when its first alert
  reading is a ``threshold_use`` row (healthy, eligible, owned once per turbine,
  so the same physical period is never counted twice).
- **Exposure.** Alert-capable scored time on ``threshold_use`` rows: readings
  where at least one part's persistence window is fully covered, so red was
  possible. Raw scored time is reported too. Each reading is 10 minutes;
  a turbine-month is 30.44 days.
- **Uncertainty.** Exact Poisson (Garwood) two-sided interval and one-sided
  upper bound on the rate, per turbine and pooled; a turbine-cluster bootstrap
  for the pooled rate. Turbines with zero exposure are reported as not
  evaluable (no rate, no interval) and are left out of pooled numbers.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from upkeep.health.levels import RED, YELLOW, HealthConfig, PersistenceTracker
from upkeep.parts import PARTS

MERGE_HOURS = 12.0
MINUTES_PER_READING = 10
DAYS_PER_MONTH = 30.44
CONFIDENCE = 0.95
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 46
LEVELS = {"red": (RED,), "alert": (YELLOW, RED)}
NOT_EVALUABLE_NOTE = "not evaluable: 0 healthy exposure in the evaluation window"


def turbine_months(n_readings: int) -> float:
    return n_readings * MINUTES_PER_READING / (24 * 60) / DAYS_PER_MONTH


# ---- replay ------------------------------------------------------------------------------------

def replay_health(rows: pd.DataFrame, config: HealthConfig, parts: Sequence[str] = PARTS) -> pd.DataFrame:
    """Replay one dataset's evaluation rows; returns one row per input row.

    Columns added: ``health`` (``None`` when unscored or skipped),
    ``alert_capable``, ``skipped_duplicate_timestamp`` and ``sustained_z``.
    """
    if rows["dataset_id"].nunique() > 1:
        raise ValueError("replay_health takes one dataset at a time (L-12)")
    out = rows.sort_values(["timestamp", "row_id"], kind="stable").reset_index(drop=True).copy()
    out = out[out["block"] >= 2].reset_index(drop=True)
    dup = out["timestamp"].duplicated(keep=False)
    out["skipped_duplicate_timestamp"] = dup
    tracker = PersistenceTracker(config)
    health: List[Optional[str]] = []
    capable: List[bool] = []
    sustained: List[float] = []
    z = out[[f"z_{p}" for p in parts]].to_numpy(dtype="float64")
    for i, ts in enumerate(pd.to_datetime(out["timestamp"])):
        if dup.iloc[i]:
            health.append(None)
            capable.append(False)
            sustained.append(np.nan)
            continue
        values = {p: (None if not np.isfinite(z[i, j]) else float(z[i, j])) for j, p in enumerate(parts)}
        assessment = tracker.update(ts, values)
        health.append(assessment.health)
        sustained.append(np.nan if assessment.sustained_z is None else assessment.sustained_z)
        # A part can only reach red once its continuous history covers the whole window
        # (PersistenceTracker counts uncovered time as z = 0). Read from the tracker itself.
        cutoff = ts - tracker._window
        capable.append(any(values[p] is not None and tracker._parts[p].run_start <= cutoff for p in parts))
    out["health"] = health
    out["alert_capable"] = capable
    # The worst part's sustained z that set the colour (health_level(sustained_z, config)); NaN if unscored.
    out["sustained_z"] = sustained
    return out


def find_episodes(replayed: pd.DataFrame, level: str = "red", merge_hours: float = MERGE_HOURS) -> List[dict]:
    """Episodes of ``level`` (``"red"`` or ``"alert"``) in one replayed dataset."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {sorted(LEVELS)}")
    merge = pd.Timedelta(hours=merge_hours)
    alerts = replayed[replayed["health"].isin(LEVELS[level])]
    episodes: List[dict] = []
    last_ts = None
    for _, r in alerts.iterrows():
        ts = pd.Timestamp(r["timestamp"])
        if last_ts is None or ts - last_ts >= merge:
            episodes.append({"start": ts, "end": ts, "n_readings": 0, "start_row_id": int(r["row_id"]),
                             "counted": bool(r["threshold_use"])})
        episodes[-1]["end"] = ts
        episodes[-1]["n_readings"] += 1
        last_ts = ts
    for e in episodes:
        e["duration_hours"] = (e["end"] - e["start"]).total_seconds() / 3600
    return episodes


def dataset_summary(rows: pd.DataFrame, config: HealthConfig, merge_hours: float = MERGE_HOURS,
                    parts: Sequence[str] = PARTS) -> dict:
    replayed = replay_health(rows, config, parts)
    thr = replayed["threshold_use"].astype(bool)
    scored = replayed["health"].notna()
    red = find_episodes(replayed, "red", merge_hours)
    alert = find_episodes(replayed, "alert", merge_hours)
    return {
        "dataset_id": rows["dataset_id"].iloc[0] if len(rows) else None,
        "turbine_id": rows["turbine_id"].iloc[0] if len(rows) else None,
        "replayed_rows": int(len(replayed)),
        "skipped_duplicate_timestamp": int(replayed["skipped_duplicate_timestamp"].sum()),
        "threshold_rows": int(thr.sum()),
        "scored_threshold_readings": int((thr & scored).sum()),
        "alert_capable_readings": int((thr & replayed["alert_capable"]).sum()),
        "red_episodes": int(sum(e["counted"] for e in red)),
        "alert_episodes": int(sum(e["counted"] for e in alert)),
        "red_episodes_uncounted": int(sum(not e["counted"] for e in red)),
        "red_readings_on_threshold_rows": int((thr & replayed["health"].eq(RED)).sum()),
        "episodes": [{**e, "start": e["start"].strftime("%Y-%m-%dT%H:%M:%S"),
                      "end": e["end"].strftime("%Y-%m-%dT%H:%M:%S")} for e in red if e["counted"]],
    }


# ---- Poisson intervals (exact, no SciPy) ----------------------------------------------------------

def _poisson_cdf(k: int, mu: float) -> float:
    if mu <= 0:
        return 1.0
    log_terms = [i * math.log(mu) - mu - math.lgamma(i + 1) for i in range(k + 1)]
    top = max(log_terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in log_terms))


def _solve_mu(k: int, target: float) -> float:
    """``mu`` with ``P(X <= k; mu) = target`` (decreasing in ``mu``)."""
    lo, hi = 0.0, max(10.0, 4.0 * (k + 10))
    for _ in range(200):
        mid = (lo + hi) / 2
        if _poisson_cdf(k, mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def poisson_interval(k: int, exposure: float, confidence: float = CONFIDENCE) -> Tuple[Optional[float], Optional[float]]:
    """Exact (Garwood) two-sided interval for a rate of ``k`` events in ``exposure``."""
    if exposure <= 0:
        return None, None
    alpha = 1 - confidence
    lower = 0.0 if k == 0 else _solve_mu(k - 1, 1 - alpha / 2)
    upper = _solve_mu(k, alpha / 2)
    return lower / exposure, upper / exposure


def poisson_upper(k: int, exposure: float, confidence: float = CONFIDENCE) -> Optional[float]:
    """Exact one-sided upper confidence bound on the rate."""
    if exposure <= 0:
        return None
    return _solve_mu(k, 1 - confidence) / exposure


def cluster_bootstrap(per_turbine: Mapping[str, Tuple[int, float]], n: int = BOOTSTRAP_SAMPLES,
                      seed: int = BOOTSTRAP_SEED, confidence: float = CONFIDENCE) -> Optional[dict]:
    """Percentile interval for the pooled rate, resampling whole turbines."""
    items = [(k, t) for k, t in per_turbine.values() if t > 0]
    if not items:
        return None
    rng = np.random.default_rng(seed)
    ks = np.array([k for k, _ in items], dtype=float)
    ts = np.array([t for _, t in items], dtype=float)
    idx = rng.integers(0, len(items), size=(n, len(items)))
    rates = ks[idx].sum(axis=1) / ts[idx].sum(axis=1)
    a = (1 - confidence) / 2
    return {"lower": float(np.quantile(rates, a)), "upper": float(np.quantile(rates, 1 - a)),
            "samples": n, "seed": seed, "clusters": len(items)}


def rate_summary(k: int, exposure_tm: float) -> dict:
    if exposure_tm <= 0:
        return {"episodes": k, "turbine_months": 0.0, "rate": None, "ci95": None, "upper95_one_sided": None,
                "upper95_if_zero_episodes": None, "evaluable": False, "note": NOT_EVALUABLE_NOTE}
    lo, hi = poisson_interval(k, exposure_tm)
    return {"episodes": k, "turbine_months": round(exposure_tm, 3), "rate": k / exposure_tm,
            "ci95": [lo, hi], "upper95_one_sided": poisson_upper(k, exposure_tm),
            "upper95_if_zero_episodes": poisson_upper(0, exposure_tm), "evaluable": True, "note": None}


# ---- report ---------------------------------------------------------------------------------------

def false_alarm_report(table: pd.DataFrame, config: HealthConfig, *, merge_hours: float = MERGE_HOURS,
                       turbines: Optional[Iterable[str]] = None, parts: Sequence[str] = PARTS,
                       bootstrap_samples: int = BOOTSTRAP_SAMPLES, bootstrap_seed: int = BOOTSTRAP_SEED) -> dict:
    """Per-dataset, per-turbine and pooled false-alarm counts for one config.

    ``turbines`` lists every turbine to report (default: those in ``table``),
    so a turbine with no evaluation rows still appears, as not evaluable.
    """
    datasets = [dataset_summary(g, config, merge_hours, parts)
                for _, g in table.groupby("dataset_id", sort=False)]
    datasets.sort(key=lambda d: int(str(d["dataset_id"]).split("-")[1]))
    all_turbines = sorted(set(turbines) if turbines is not None else set(table["turbine_id"]))
    per_turbine = {}
    for t in all_turbines:
        ds = [d for d in datasets if d["turbine_id"] == t]
        capable = sum(d["alert_capable_readings"] for d in ds)
        raw = sum(d["scored_threshold_readings"] for d in ds)
        tm = turbine_months(capable)
        per_turbine[t] = {
            "datasets": [d["dataset_id"] for d in ds],
            "alert_capable_turbine_months": round(tm, 3),
            "scored_turbine_months": round(turbine_months(raw), 3),
            "red": rate_summary(sum(d["red_episodes"] for d in ds), tm),
            "alert": rate_summary(sum(d["alert_episodes"] for d in ds), tm),
        }
    evaluable = {t: v for t, v in per_turbine.items() if v["red"]["evaluable"]}
    pooled = {}
    for level in ("red", "alert"):
        k = sum(v[level]["episodes"] for v in evaluable.values())
        tm = sum(v["alert_capable_turbine_months"] for v in evaluable.values())
        pooled[level] = {**rate_summary(k, tm),
                         "bootstrap_turbine_cluster": cluster_bootstrap(
                             {t: (v[level]["episodes"], v["alert_capable_turbine_months"]) for t, v in evaluable.items()},
                             bootstrap_samples, bootstrap_seed)}
    total_tm = sum(v["alert_capable_turbine_months"] for v in evaluable.values())
    for t, v in per_turbine.items():
        v["share_of_pooled_exposure"] = round(v["alert_capable_turbine_months"] / total_tm, 3) if total_tm else 0.0
    return {
        "config": {"yellow_z": config.yellow_z, "red_z": config.red_z, "persistence_hours": config.persistence_hours,
                   "max_gap_minutes": config.max_gap_minutes},
        "merge_hours": merge_hours,
        "confidence": CONFIDENCE,
        "anomaly_score_used": False,
        "evaluable_turbines": sorted(evaluable),
        "not_evaluable_turbines": sorted(set(per_turbine) - set(evaluable)),
        "pooled_over": sorted(evaluable),
        "pooled": pooled,
        "per_turbine": per_turbine,
        "datasets": datasets,
    }
