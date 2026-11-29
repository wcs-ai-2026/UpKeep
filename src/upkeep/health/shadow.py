"""Shadow evaluation of anomaly policy P1 for SCRUM-46 (Phase 5).

P1: the Isolation Forest anomaly score may raise a GREEN reading to YELLOW,
never to red. This module only *measures* P1 on validation data. It does not
change :mod:`upkeep.health.levels`, ``score.py`` or live scoring; the
delivered colours stay P0 (L-03: anomaly score excluded). Locked test periods
are never read.

Fixed inputs
------------
- Parts thresholds: ``VALIDATED_CONFIG`` (the kept placeholder)
  (yellow 3, red 5, 3 h, max gap 60 min; Lead decision 2026-11-22).
- Anomaly persistence: the same ``persistence_hours`` and ``max_gap_minutes``
  as the parts, applied by the existing :class:`PersistenceTracker` to one
  extra pseudo-part (lowest value over the window; uncovered time counts as
  normal).
- ``anomaly_yellow`` candidates: the 99.0, 99.5 and 99.9th percentile of the
  RAW, unclipped Isolation Forest score (``-score_samples``) on the block's
  calibration rows (the up-to-two preceding blocks the forest was fitted on).
  The deployed ``predict_score`` clips at its own 99th percentile (L6), so
  thresholds above it could not be told apart on the clipped scale.
  The pseudo-part value is ``raw / threshold``; it is "anomalous" at >= 1.

Pre-registered adoption test (fixed by the Lead on 2026-11-23, before running)
-----------------------------------------------------------------------------
Leave one turbine out: ``anomaly_yellow`` is chosen on the other evaluable
turbines (feasible = Phase 4 budgets; objective = share of all-parts drifts
reaching yellow within 7 days; tie-breaks: single-part yellow within 7 days,
then the higher percentile), then scored on the held-out turbine. P1 passes
only if, pooled over held-out turbines:

1. the all-parts-at-half-rate drifts reaching yellow within 7 days gain at
   least 5 percentage points over P0;
2. the turbine-cluster bootstrap 95% interval on that gain has lower end > 0;
3. false yellow-or-red episodes stay <= 2 per turbine-month;
4. red is unchanged (episodes and drifts reaching red within 14 days);
5. single-part drifts reaching yellow within 7 days do not drop.

Passing only allows P1 to be presented for an L-03 decision (Lead, Karim,
Satujan); an anomaly-only yellow has no part reason for ``explain()``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from upkeep.health import alarms, drift, folds, tuning, validation
from upkeep.health.levels import GREEN, YELLOW, VALIDATED_CONFIG, HealthConfig
from upkeep.ids import dataset_number, format_dataset_id
from upkeep.parts import PARTS

BASE_CONFIG = VALIDATED_CONFIG
QUANTILES: Tuple[float, ...] = (99.0, 99.5, 99.9)
OFF = "off"
ANOMALY_PART = "anomaly"
GAIN_PP = 5.0
DETECT_DAYS = 7
RED_DAYS = 14
RECORD_SCHEMA = "upkeep.health.shadow/phase5-report/1"
STATUS = ("shadow evaluation on SCRUM-46 rolling-origin validation only; NOT evaluated on locked test "
          "periods; delivered colours remain P0 (anomaly score excluded, L-03)")


def label(q: float) -> str:
    return f"p{q:g}"


def ratio_col(q: float) -> str:
    return f"anomaly_ratio_{label(q)}"


def anomaly_config(base: HealthConfig = BASE_CONFIG) -> HealthConfig:
    """Pseudo-part config: 'yellow' at ratio >= 1; red is unreachable."""
    return HealthConfig(yellow_z=1.0, red_z=1e9, persistence_hours=base.persistence_hours,
                        max_gap_minutes=base.max_gap_minutes)


# ---- raw (unclipped) anomaly score ------------------------------------------------------------------

def raw_score(model, X: pd.DataFrame) -> Tuple[np.ndarray, str]:
    """Unclipped anomaly score (higher = more unusual) and how it was obtained.

    For Varun's ``IsolationForestAnomalyModel`` this is ``-model.model.score_samples``,
    the same quantity ``predict_score`` rescales and clips. Test doubles may
    provide ``raw_score(X)``. Anything else is an error, never a silent fallback.
    """
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "score_samples"):
        return -np.asarray(inner.score_samples(X[model.features]), dtype="float64"), "score_samples"
    if hasattr(model, "raw_score"):
        return np.asarray(model.raw_score(X), dtype="float64"), "raw_score"
    raise TypeError(f"{type(model).__name__} exposes no unclipped score")


def _residual_matrix(df: pd.DataFrame, parts: Sequence[str] = PARTS) -> pd.DataFrame:
    return df[[f"residual_{p}" for p in parts]].set_axis(list(parts), axis=1)


def add_anomaly_ratios(rows: pd.DataFrame, anomaly_models: Mapping[int, object],
                       quantiles: Sequence[float] = QUANTILES,
                       calibration_blocks: int = folds.CALIBRATION_BLOCKS) -> Tuple[pd.DataFrame, dict]:
    """Add ``anomaly_ratio_<q>`` columns (raw / block threshold) to one dataset's fold rows.

    Each block's thresholds come from the raw scores of the rows that block's
    forest was fitted on (complete residuals in the preceding blocks), never
    from the block itself.
    """
    out = rows.copy()
    for q in quantiles:
        out[ratio_col(q)] = np.nan
    res_cols = [f"residual_{p}" for p in PARTS]
    record = {}
    for b in sorted(int(x) for x in out["block"].unique() if x >= 2):
        model = anomaly_models.get(b)
        if model is None:
            record[str(b)] = {"status": "no_anomaly_model"}
            continue
        src_blocks = list(range(max(1, b - calibration_blocks), b))
        source = out[out["block"].isin(src_blocks) & out[res_cols].notna().all(axis=1)]
        src_raw, how = raw_score(model, _residual_matrix(source))
        thresholds = {label(q): float(np.percentile(src_raw, q)) for q in quantiles}
        target = out[(out["block"] == b) & out[res_cols].notna().all(axis=1)]
        entry = {"status": "scored", "source_blocks": src_blocks, "n_source": int(len(source)),
                 "n_scored": int(len(target)), "raw_source": how, "thresholds": thresholds}
        hi = getattr(model, "score_hi", None)
        if hi is not None:                                   # L6: where predict_score saturates at 1.0
            entry["clip_raw_value"] = float(hi)
            entry["thresholds_above_clip"] = sorted(k for k, v in thresholds.items() if v > hi)
        if len(target):
            raw, _ = raw_score(model, _residual_matrix(target))
            for q in quantiles:
                out.loc[target.index, ratio_col(q)] = raw / thresholds[label(q)]
            entry["share_scored_above"] = {label(q): float(np.mean(raw >= thresholds[label(q)])) for q in quantiles}
        record[str(b)] = entry
    return out, record


def rescore_injected(window: pd.DataFrame, injected: pd.DataFrame, anomaly_models: Mapping[int, object],
                     record: Mapping[str, dict], quantiles: Sequence[float] = QUANTILES) -> pd.DataFrame:
    """Anomaly ratios for a drifted copy, with each block's own forest and thresholds.

    Injected residual = baseline residual + (injected z - baseline z) * noise, so
    rows the drift did not touch keep exactly their baseline residual and score.
    """
    out = injected.copy()
    for p in PARTS:
        dz = out[f"z_{p}"].to_numpy(dtype="float64") - window[f"z_{p}"].to_numpy(dtype="float64")
        dz = np.where(np.isfinite(dz), dz, 0.0)
        res = window[f"residual_{p}"].to_numpy(dtype="float64") + dz * window[f"noise_{p}"].to_numpy(dtype="float64")
        # a residual the drift made unusable (e.g. noise missing) stays as the copy's z says
        res[~np.isfinite(out[f"z_{p}"].to_numpy(dtype="float64")) & np.isfinite(window[f"z_{p}"].to_numpy(dtype="float64"))] = np.nan
        out[f"residual_{p}"] = res
    for q in quantiles:
        out[ratio_col(q)] = np.nan
    res_cols = [f"residual_{p}" for p in PARTS]
    for b in sorted(int(x) for x in out["block"].unique()):
        model, entry = anomaly_models.get(b), record.get(str(b), {})
        if model is None or entry.get("status") != "scored":
            continue
        sel = (out["block"] == b) & out[res_cols].notna().all(axis=1)
        if not sel.any():
            continue
        raw, _ = raw_score(model, _residual_matrix(out[sel]))
        for q in quantiles:
            out.loc[sel, ratio_col(q)] = raw / entry["thresholds"][label(q)]
    return out


# ---- P1 replay -------------------------------------------------------------------------------------

def replay_variants(rows: pd.DataFrame, quantiles: Sequence[float] = QUANTILES,
                    base: HealthConfig = BASE_CONFIG) -> Tuple[pd.DataFrame, Dict[str, pd.Series]]:
    """Parts replay (P0) plus the P1 colour for each ``anomaly_yellow`` percentile.

    P1 colour = P0 colour, except GREEN becomes YELLOW while the anomaly
    pseudo-part's sustained ratio is >= 1. Red and unscored readings never change.
    """
    rep = alarms.replay_health(rows, base)
    h0 = rep["health"].to_numpy(dtype=object)
    green = rep["health"].eq(GREEN).to_numpy()
    variants = {OFF: rep["health"]}
    acfg = anomaly_config(base)
    for q in quantiles:
        arep = alarms.replay_health(rows.assign(z_anomaly=rows[ratio_col(q)]), acfg, parts=(ANOMALY_PART,))
        if not np.array_equal(arep["row_id"].to_numpy(), rep["row_id"].to_numpy()):
            raise AssertionError("anomaly replay is not aligned with the parts replay")
        flag = arep["health"].eq(YELLOW).to_numpy()
        variants[label(q)] = pd.Series(np.where(green & flag, YELLOW, h0), index=rep.index, dtype=object)
    return rep, variants


def _with_health(rep: pd.DataFrame, health: pd.Series) -> pd.DataFrame:
    return rep[["timestamp", "row_id", "threshold_use"]].assign(health=health)


# ---- precomputation over all datasets ----------------------------------------------------------------

def precompute(dataset_ids=None, *, root: Optional[Path] = None, quantiles: Sequence[float] = QUANTILES,
               base: HealthConfig = BASE_CONFIG, n_onsets: int = drift.ONSETS_PER_DATASET,
               seed: int = drift.ONSET_SEED, model_factory=folds.default_model_factory,
               anomaly_factory=folds.default_anomaly_factory) -> dict:
    """False-alarm counts and drift detection days for P0 and every P1 percentile."""
    assessed, split_record = validation.build_validation_split(root=root)
    available = sorted(assessed["dataset_id"].unique(), key=dataset_number)
    ids = [format_dataset_id(d) for d in (dataset_ids if dataset_ids is not None else available)]
    turbines = sorted(assessed.loc[assessed["dataset_id"].isin(ids), "turbine_id"].unique())
    variants = [OFF] + [label(q) for q in quantiles]
    counts = {v: {t: {"red": 0, "alert": 0} for t in turbines} for v in variants}
    exposure = {t: 0 for t in turbines}
    trials, tables, blocks = [], [], {}
    scenario_list = drift.scenarios()
    for dataset_id in sorted(ids, key=dataset_number):
        capture: Dict = {}
        rows, _ = folds.run_dataset(dataset_id, assessed, folds.read_training_rows(dataset_id, root),
                                    model_factory=model_factory, anomaly_factory=anomaly_factory, capture=capture)
        tables.append(rows)
        if rows.empty:
            continue
        turbine = rows["turbine_id"].iloc[0]
        rows, record = add_anomaly_ratios(rows, capture["anomaly_models"], quantiles)
        blocks[dataset_id] = record
        rep, health = replay_variants(rows, quantiles, base)
        exposure[turbine] += int((rep["threshold_use"] & rep["alert_capable"]).sum())
        for v in variants:
            framed = _with_health(rep, health[v])
            for lvl in ("red", "alert"):
                counts[v][turbine][lvl] += sum(e["counted"] for e in alarms.find_episodes(framed, lvl))
        ev = rows[rows["block"] >= 2].sort_values(["timestamp", "row_id"], kind="stable").reset_index(drop=True)
        ts = pd.to_datetime(ev["timestamp"])
        for onset in drift.choose_onsets(rows, n_onsets, seed):
            window = ev[(ts >= onset - pd.Timedelta(days=drift.WARMUP_DAYS))
                        & (ts <= onset + pd.Timedelta(days=drift.RAMP_DAYS))].reset_index(drop=True)
            base_rep, base_h = replay_variants(window, quantiles, base)
            for sc in scenario_list:
                inj = drift.inject_window(window, capture["frame"], capture["models"], sc, onset)
                inj = rescore_injected(window, inj, capture["anomaly_models"], record, quantiles)
                inj_rep, inj_h = replay_variants(inj, quantiles, base)
                for v in variants:
                    b, i = _with_health(base_rep, base_h[v]), _with_health(inj_rep, inj_h[v])
                    trials.append({"dataset_id": dataset_id, "turbine_id": turbine,
                                   "onset": onset.strftime("%Y-%m-%dT%H:%M:%S"), "scenario": sc.name,
                                   "rate": sc.rate, "n_parts": len(sc.parts), "variant": v,
                                   "days_to_alert": drift._detection_days(i, b, onset, "alert"),
                                   "days_to_red": drift._detection_days(i, b, onset, "red")})
    table = pd.concat(tables, ignore_index=True)
    return {"turbines": turbines, "variants": variants, "quantiles": list(quantiles),
            "counts": counts, "exposure": exposure, "trials": pd.DataFrame(trials), "blocks": blocks,
            "provenance": {"validation_split_sha256": split_record["record_sha256"],
                           "fold_table_sha256": folds._table_hash(table), "datasets": ids,
                           "onsets_per_dataset": n_onsets, "onset_seed": seed,
                           "base_config": {"yellow_z": base.yellow_z, "red_z": base.red_z,
                                           "persistence_hours": base.persistence_hours,
                                           "max_gap_minutes": base.max_gap_minutes},
                           "merge_hours": alarms.MERGE_HOURS}}


# ---- evaluation, selection, LOTO, verdict -------------------------------------------------------------

def _hits(days: pd.Series, horizon: float) -> np.ndarray:
    return (days.to_numpy(dtype="float64") <= horizon)


def _share(days: pd.Series, horizon: float) -> Optional[float]:
    return float(_hits(days, horizon).mean()) if len(days) else None


def evaluate(state: dict, variant: str, turbines: Sequence[str]) -> dict:
    turbines = sorted(turbines)
    per = {}
    for t in turbines:
        tm = alarms.turbine_months(state["exposure"].get(t, 0))
        per[t] = {"turbine_months": round(tm, 3),
                  "red": alarms.rate_summary(state["counts"][variant][t]["red"], tm),
                  "alert": alarms.rate_summary(state["counts"][variant][t]["alert"], tm)}
    evaluable = [t for t in turbines if per[t]["red"]["evaluable"]]
    tm = sum(per[t]["turbine_months"] for t in evaluable)
    pooled = {lvl: alarms.rate_summary(sum(per[t][lvl]["episodes"] for t in evaluable), tm) for lvl in ("red", "alert")}
    tr = state["trials"]
    d = tr[(tr["variant"] == variant) & tr["turbine_id"].isin(turbines)] if len(tr) else tr
    multi, single = (d[d["n_parts"] > 1], d[d["n_parts"] == 1]) if len(d) else (d, d)
    detection = {"n_multi": int(len(multi)), "n_single": int(len(single)),
                 "multi_alert_within_7d": _share(multi["days_to_alert"], DETECT_DAYS) if len(d) else None,
                 "single_alert_within_7d": _share(single["days_to_alert"], DETECT_DAYS) if len(d) else None,
                 "red_within_14d": _share(d["days_to_red"], RED_DAYS) if len(d) else None,
                 "alert_within_7d": _share(d["days_to_alert"], DETECT_DAYS) if len(d) else None}
    return {"variant": variant, "turbines": turbines, "evaluable_turbines": evaluable, "per_turbine": per,
            "pooled": pooled, "worst_turbine_red_rate": max((per[t]["red"]["rate"] for t in evaluable), default=None),
            "detection": detection}


def select_variant(state: dict, turbines: Sequence[str]) -> dict:
    """Best feasible P1 percentile on ``turbines``; ``off`` if none is feasible."""
    feasible, rejected = [], {}
    for q in state["quantiles"]:
        res = evaluate(state, label(q), turbines)
        ok, why = tuning.feasibility(res)
        if ok:
            feasible.append((q, res))
        else:
            rejected[label(q)] = why
    if not feasible:
        return {"chosen": OFF, "feasible": [], "rejected": rejected,
                "note": "no anomaly_yellow percentile meets the budgets on the training turbines"}
    feasible.sort(key=lambda x: (-(x[1]["detection"]["multi_alert_within_7d"] or 0.0),
                                 -(x[1]["detection"]["single_alert_within_7d"] or 0.0), -x[0]))
    return {"chosen": label(feasible[0][0]), "feasible": [label(q) for q, _ in feasible], "rejected": rejected,
            "note": None}


def _paired(state: dict, turbine: str, variant: str) -> Tuple[np.ndarray, np.ndarray]:
    """Multi-part trial hits (yellow within 7 d) for ``variant`` and for P0, aligned trial by trial."""
    tr = state["trials"]
    key = ["dataset_id", "onset", "scenario"]
    mine = tr[(tr["turbine_id"] == turbine) & (tr["n_parts"] > 1)]
    a = mine[mine["variant"] == variant].sort_values(key, kind="stable")
    b = mine[mine["variant"] == OFF].sort_values(key, kind="stable")
    if not (a[key].to_numpy() == b[key].to_numpy()).all():
        raise AssertionError("P1 and P0 trials are not paired")
    return _hits(a["days_to_alert"], DETECT_DAYS), _hits(b["days_to_alert"], DETECT_DAYS)


def gain_bootstrap(pairs: Mapping[str, Tuple[np.ndarray, np.ndarray]], n: int = alarms.BOOTSTRAP_SAMPLES,
                   seed: int = alarms.BOOTSTRAP_SEED, confidence: float = alarms.CONFIDENCE) -> Optional[dict]:
    """Percentile interval for the pooled gain (percentage points), resampling whole turbines."""
    items = [(p.sum(), o.sum(), len(p)) for p, o in pairs.values() if len(p)]
    if not items:
        return None
    hp, ho, nn = (np.array(x, dtype=float) for x in zip(*items))
    idx = np.random.default_rng(seed).integers(0, len(items), size=(n, len(items)))
    gains = 100 * (hp[idx].sum(axis=1) - ho[idx].sum(axis=1)) / nn[idx].sum(axis=1)
    a = (1 - confidence) / 2
    return {"lower": float(np.quantile(gains, a)), "upper": float(np.quantile(gains, 1 - a)),
            "samples": n, "seed": seed, "clusters": len(items)}


def loto(state: dict) -> dict:
    evaluable_all = [t for t in state["turbines"] if state["exposure"].get(t, 0) > 0]
    folds_out, pairs, held = [], {}, {"p1": [], "p0": []}
    for t in state["turbines"]:
        train = [x for x in evaluable_all if x != t]
        choice = select_variant(state, train)
        p1, p0 = evaluate(state, choice["chosen"], [t]), evaluate(state, OFF, [t])
        entry = {"held_out": t, "training_turbines": train, "chosen": choice["chosen"],
                 "feasible_on_training": choice["feasible"], "rejected_on_training": choice["rejected"],
                 "evaluable": p1["pooled"]["red"]["evaluable"], "held_out_p1": p1, "held_out_p0": p0,
                 "note": p1["pooled"]["red"]["note"] or choice["note"]}
        folds_out.append(entry)
        if entry["evaluable"]:
            held["p1"].append(p1)
            held["p0"].append(p0)
            pairs[t] = _paired(state, t, choice["chosen"])
    pooled = {k: _pool(v) for k, v in held.items()}
    hp = sum(p.sum() for p, _ in pairs.values())
    ho = sum(o.sum() for _, o in pairs.values())
    n = sum(len(p) for p, _ in pairs.values())
    gain = 100 * (hp - ho) / n if n else None
    return {"folds": folds_out, "pooled_held_out": pooled,
            "multi_part_gain": {"n_trials": int(n), "p1_hits": int(hp), "p0_hits": int(ho), "gain_pp": gain,
                                "bootstrap_turbine_cluster": gain_bootstrap(pairs)},
            "not_evaluable_turbines": [f["held_out"] for f in folds_out if not f["evaluable"]]}


def _pool(results: Sequence[dict]) -> dict:
    tm = sum(r["pooled"]["red"]["turbine_months"] for r in results)
    out = {lvl: alarms.rate_summary(sum(r["pooled"][lvl]["episodes"] for r in results), tm) for lvl in ("red", "alert")}
    out["red_episodes_by_turbine"] = {r["turbines"][0]: r["pooled"]["red"]["episodes"] for r in results}
    out["worst_turbine_alert_rate"] = max((r["pooled"]["alert"]["rate"] for r in results), default=None)
    for key, nkey in (("multi_alert_within_7d", "n_multi"), ("single_alert_within_7d", "n_single"),
                      ("red_within_14d", None), ("alert_within_7d", None)):
        w = [(r["detection"][key], r["detection"]["n_multi"] + r["detection"]["n_single"] if nkey is None
              else r["detection"][nkey]) for r in results if r["detection"][key] is not None]
        tot = sum(x for _, x in w)
        out[key] = sum(v * x for v, x in w) / tot if tot else None
    out["pooled_over"] = [r["turbines"][0] for r in results]
    return out


def verdict(loto_out: dict, gain_pp: float = GAIN_PP, alert_budget: float = tuning.BUDGET["alert_point"]) -> dict:
    p1, p0 = loto_out["pooled_held_out"]["p1"], loto_out["pooled_held_out"]["p0"]
    g = loto_out["multi_part_gain"]
    boot = g["bootstrap_turbine_cluster"]
    checks = {
        "gain_at_least_%gpp" % gain_pp: g["gain_pp"] is not None and g["gain_pp"] >= gain_pp,
        "gain_bootstrap_lower_above_0": boot is not None and boot["lower"] > 0,
        "held_out_false_yellow_or_red_within_budget": p1["alert"]["evaluable"] and p1["alert"]["rate"] <= alert_budget,
        "red_unchanged": (p1["red_episodes_by_turbine"] == p0["red_episodes_by_turbine"]
                          and p1["red_within_14d"] == p0["red_within_14d"]),
        "single_part_yellow_not_lower": (p1["single_alert_within_7d"] is not None
                                         and p1["single_alert_within_7d"] >= p0["single_alert_within_7d"]),
    }
    checks = {k: bool(v) for k, v in checks.items()}
    passed = all(checks.values())
    return {"checks": checks, "passed": passed,
            "conclusion": ("P1 meets the pre-registered criterion on held-out turbines; it may be PRESENTED for an "
                           "L-03 decision (Lead, Karim, Satujan). Nothing is adopted automatically."
                           if passed else
                           "P1 does not meet the pre-registered criterion; P0 (anomaly score excluded) stays.")}


def report(state: dict) -> dict:
    evaluable = [t for t in state["turbines"] if state["exposure"].get(t, 0) > 0]
    loto_out = loto(state)
    final = select_variant(state, evaluable)
    return {
        "schema": RECORD_SCHEMA,
        "status": STATUS,
        "policy_evaluated": "P1: anomaly score may raise green to yellow only (never red)",
        "pre_registered_criterion": {
            "fixed_on": "2026-11-23, before running",
            "metric": "share of all-parts-at-half-rate drifts reaching yellow within 7 days, LOTO held-out",
            "gain_pp_at_least": GAIN_PP, "bootstrap_lower_above": 0.0,
            "held_out_false_yellow_or_red_at_most": tuning.BUDGET["alert_point"],
            "red": "unchanged", "single_part_yellow_within_7d": "not lower"},
        "anomaly_yellow_candidates": [label(q) for q in state["quantiles"]],
        "anomaly_scale": "raw unclipped Isolation Forest score (-score_samples); threshold = percentile of the "
                         "block's calibration rows (preceding blocks only)",
        "provenance": state["provenance"],
        "turbines": state["turbines"],
        "evaluable_turbines": evaluable,
        "in_sample": {v: evaluate(state, v, evaluable) for v in state["variants"]},
        "final_selection_all_turbines": final,
        "loto": loto_out,
        "verdict": verdict(loto_out),
        "calibration_blocks": state["blocks"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SCRUM-46 Phase 5: shadow evaluation of anomaly policy P1.",
                                     allow_abbrev=False)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="where to write phase5_report.json and phase5_trials.csv (not models_saved/)")
    parser.add_argument("--onsets", type=int, default=drift.ONSETS_PER_DATASET)
    args = parser.parse_args(argv)
    state = precompute(args.datasets, root=args.data_dir, n_onsets=args.onsets)
    sources = {e.get("raw_source") for rec in state["blocks"].values() for e in rec.values() if "raw_source" in e}
    if sources != {"score_samples"}:
        raise SystemExit(f"expected raw Isolation Forest scores from score_samples, got {sorted(map(str, sources))}")
    rep = report(state)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state["trials"].to_csv(args.output_dir / "phase5_trials.csv", index=False)
    (args.output_dir / "phase5_report.json").write_text(
        json.dumps(rep, sort_keys=True, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    g = rep["loto"]["multi_part_gain"]
    print(json.dumps({"verdict": rep["verdict"], "gain": g,
                      "held_out_p1_alert": rep["loto"]["pooled_held_out"]["p1"]["alert"],
                      "chosen_per_fold": {f["held_out"]: f["chosen"] for f in rep["loto"]["folds"]},
                      "fold_table_sha256": rep["provenance"]["fold_table_sha256"]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
