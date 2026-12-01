"""Rolling-origin out-of-sample residuals for SCRUM-46 validation (Phase 2).

Turns the eligibility masks from :mod:`upkeep.health.validation` into
chronological, out-of-sample residuals, z-scores and anomaly scores that later
phases use to count false alarms and select thresholds. No thresholds are
chosen here, nothing is saved to ``models_saved/`` or ``predictions/``, and
health scoring, persistence and replay are untouched.

Method (approved for SCRUM-46)
------------------------------
Per dataset, with ``E`` = the dataset's last training timestamp:

- **Blocks.** Origins ``O_b = E - (7 - b) months`` for ``b = 1..6``. Block ``b``
  is ``O_b <= t < O_{b+1}`` (block 6 runs to ``E`` inclusive), i.e. months 7-12
  of the training year. Rows before ``O_1`` are only ever fitting data.
- **Models (T-07, per dataset).** For each part and block, a fresh
  :class:`upkeep.models.lgbm_nbm.LightGBMNormalModel` (Varun's class, used as
  is) is fitted on this dataset's ``eligible_fit`` rows with ``t < O_b`` and a
  known target (missing features are left to LightGBM, as in the training
  scripts), then predicts block ``b`` only.
- **Residuals (L-07).** ``actual - expected`` for ``eligible_calibration`` rows
  of block ``b``; ``NaN`` when the target or any model feature is missing, the
  same rule live scoring applies.
- **Calibration.** For block ``b >= 2``: each part's noise level is
  ``1.4826 * MAD`` (:func:`upkeep.health.noise.robust_spread`) of out-of-sample
  residuals from the up-to-2 preceding blocks, and a fresh
  :class:`upkeep.models.iforest.IsolationForestAnomalyModel` (Varun's class) is
  fitted on the residual vectors of the same rows. Block ``b`` is then scored
  with them. Block 1 is calibration only.
- **Threshold rows.** ``threshold_use`` = ``eligible_threshold`` (once per
  turbine) in blocks 2-6 with at least one finite z. Leave-one-turbine-out
  applies to threshold selection only (Phase 4).

Features
--------
Built in memory with Satujan's :func:`upkeep.features.make_features` from the
dataset's **training rows only** (test rows are dropped right after reading and
are never featurised). Features use only past readings and the test period
follows training, so this equals featurising the whole file. The cleaned files'
precomputed gearbox features (which the deployed gearbox models were trained
on) are checked against it; any disagreement raises.

Feature lists are transcribed from ``train_lgbm_gearbox.py`` and
``train_lgbm_generator.py`` (:data:`DOCUMENTED_FEATURES`). When deployed models
are available, :func:`check_deployed_features` compares them and raises on any
difference.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import platform
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from upkeep.features import make_features
from upkeep.health import validation
from upkeep.health.noise import MIN_CALIBRATION_ROWS, robust_spread
from upkeep.ids import dataset_number, format_dataset_id
from upkeep.parts import PART_SENSORS, PARTS
from upkeep.paths import data_dir

RECORD_SCHEMA = "upkeep.health.folds/fold-record/1"

N_BLOCKS = 6                 # months 7-12 of the training year
CALIBRATION_BLOCKS = 2       # noise / Isolation Forest use up to 2 preceding blocks
MIN_FIT_ROWS = 1000          # a fold with fewer usable fitting rows is skipped (recorded)
FIRST_TRAIN_MONTH = 7        # block b is month (6 + b) of the training year
MINUTES_PER_READING = 10
DAYS_PER_MONTH = 30.44

_BASE = ["wind_speed_avg", "grid_power_avg", "ambient_temp", "gust_factor", "turbulence", "wind_jump",
         "gusts_last_24h", "gusts_last_7d", "hour_of_day"]
# Transcribed from train_lgbm_gearbox.py (FEATURES) and train_lgbm_generator.py (BASE_FEATURES + own lag).
DOCUMENTED_FEATURES: Dict[str, List[str]] = {
    "gearbox_bearing": _BASE[:8] + ["temp_1h_ago", "hour_of_day"],
    "generator_bearing_1": _BASE + ["generator_bearing_1_temp_1h_ago"],
    "generator_bearing_2": _BASE + ["generator_bearing_2_temp_1h_ago"],
}
FEATURE_SOURCE = "upkeep.features.make_features on training rows only"
# Precomputed columns in Data/cln that the deployed gearbox models were trained on.
CLN_FEATURE_COLUMNS = ("gust_factor", "turbulence", "wind_jump", "gusts_last_24h", "gusts_last_7d",
                       "temp_1h_ago", "hour_of_day")
RAW_COLUMNS = ("timestamp", "row_id", "split", "turbine_id", "wind_speed_avg", "wind_speed_max", "wind_speed_std",
               "grid_power_avg", "ambient_temp") + tuple(PART_SENSORS.values())

MODEL_CLASS = ("upkeep.models.lgbm_nbm", "LightGBMNormalModel")
ANOMALY_CLASS = ("upkeep.models.iforest", "IsolationForestAnomalyModel")

ROLE_CALIBRATION_ONLY = "calibration_only"
ROLE_EVALUATION = "evaluation"


def _load_class(spec: Tuple[str, str]):
    module, name = spec
    return getattr(importlib.import_module(module), name)


def default_model_factory(part: str):
    """A fresh, untrained instance of Varun's normal-behaviour model."""
    return _load_class(MODEL_CLASS)()


def default_anomaly_factory():
    """A fresh, untrained instance of Varun's Isolation Forest model."""
    return _load_class(ANOMALY_CLASS)()


# ---- blocks --------------------------------------------------------------------------------

def block_origins(train_end, n_blocks: int = N_BLOCKS) -> List[pd.Timestamp]:
    """``[O_1, ..., O_n]`` with ``O_b = train_end - (n + 1 - b) months``."""
    end = pd.Timestamp(train_end)
    return [end - pd.DateOffset(months=n_blocks + 1 - b) for b in range(1, n_blocks + 1)]


def assign_blocks(timestamps: pd.Series, origins: Sequence[pd.Timestamp], train_end) -> pd.Series:
    """Block number (1..n) per timestamp; 0 before ``O_1``; -1 after ``train_end`` or NaT."""
    ts = pd.to_datetime(timestamps)
    block = pd.Series(0, index=ts.index, dtype="int64")
    for b, origin in enumerate(origins, start=1):
        block[ts >= origin] = b
    block[ts.isna() | (ts > pd.Timestamp(train_end))] = -1
    return block


# ---- features --------------------------------------------------------------------------------

def read_training_rows(dataset_id, root: Optional[Path] = None) -> pd.DataFrame:
    """Read the cleaned file and keep only ``split == "train"`` rows."""
    path = validation.cleaned_path(dataset_id, root)
    if not path.is_file():
        raise FileNotFoundError(f"No cleaned data for {format_dataset_id(dataset_id)}: {path}")
    header = pd.read_csv(path, sep=";", nrows=0).columns
    missing = [c for c in RAW_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    usecols = list(RAW_COLUMNS) + [c for c in CLN_FEATURE_COLUMNS if c in header]
    df = pd.read_csv(path, sep=";", usecols=usecols)
    train = df[df["split"] == validation.TRAIN_SPLIT].copy()  # test rows are discarded here
    train["timestamp"] = pd.to_datetime(train["timestamp"])
    return train


def build_features(train_rows: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Features for training rows, plus the check against the precomputed gearbox columns."""
    if (train_rows["split"] != validation.TRAIN_SPLIT).any():
        raise ValueError("build_features only accepts training rows")
    # Same call as upkeep.features.main (which built the deployed generator features): a STABLE sort on
    # timestamp only, keeping file order among equal timestamps (e.g. the folded 2023-02-28 readings).
    # Re-ordering ties (e.g. by row_id) changes wind_jump and the 1-hour lags on those rows.
    ordered = train_rows.sort_values("timestamp", kind="stable")
    feats = make_features(ordered).set_index("row_id")
    check = {}
    for column in CLN_FEATURE_COLUMNS:
        if column not in train_rows.columns:
            continue
        stored = train_rows.set_index("row_id")[column].astype("float64")
        rebuilt = feats.loc[stored.index, column].astype("float64")
        agree = np.isclose(stored.to_numpy(), rebuilt.to_numpy(), equal_nan=True)
        check[column] = float(agree.mean()) if len(agree) else 1.0
        if not agree.all():
            raise ValueError(
                f"make_features disagrees with the precomputed '{column}' for {int((~agree).sum())} training "
                "row(s); the deployed gearbox models were trained on the precomputed column, so the folds "
                "would not mirror them"
            )
    return feats, check


def check_deployed_features(store, dataset_ids: Iterable, parts: Sequence[str] = PARTS) -> dict:
    """Compare deployed models' feature lists with :data:`DOCUMENTED_FEATURES`.

    ``store`` needs ``get(dataset_id, part)`` (e.g. :class:`ModelStore`).
    Returns ``{dataset_id: {part: "match" | "unavailable"}}``; raises on a mismatch.
    """
    out = {}
    for dataset_id in dataset_ids:
        key = format_dataset_id(dataset_id)
        out[key] = {}
        for part in parts:
            model = store.get(key, part)
            if model is None:
                out[key][part] = "unavailable"
                continue
            deployed = list(getattr(model, "features", None) or [])
            if deployed != DOCUMENTED_FEATURES[part]:
                raise ValueError(f"{key} {part}: deployed features {deployed} != documented "
                                 f"{DOCUMENTED_FEATURES[part]}")
            out[key][part] = "match"
    return out


# ---- one dataset --------------------------------------------------------------------------------

def _stats(residuals: np.ndarray) -> dict:
    finite = residuals[np.isfinite(residuals)]
    if finite.size == 0:
        return {"n_residuals": 0, "mae": None, "bias": None}
    return {"n_residuals": int(finite.size), "mae": float(np.mean(np.abs(finite))), "bias": float(np.mean(finite))}


def run_dataset(dataset_id, assessed: pd.DataFrame, train_rows: pd.DataFrame, *,
                parts: Sequence[str] = PARTS,
                model_factory: Callable = default_model_factory,
                anomaly_factory: Optional[Callable] = default_anomaly_factory,
                n_blocks: int = N_BLOCKS, calibration_blocks: int = CALIBRATION_BLOCKS,
                min_fit_rows: int = MIN_FIT_ROWS,
                min_calibration_rows: int = MIN_CALIBRATION_ROWS,
                capture: Optional[dict] = None) -> Tuple[pd.DataFrame, dict]:
    """Out-of-sample residuals, z-scores and anomaly scores for one dataset.

    ``assessed`` is this dataset's slice of :func:`validation.assess_readings`;
    ``train_rows`` its cleaned training rows (:func:`read_training_rows`).
    Returns ``(rows, record)``; ``rows`` has one row per ``eligible_calibration``
    reading in blocks 1..n.

    ``capture`` (optional dict) receives ``"frame"`` (training rows with
    features and blocks), ``"models"`` (``{(part, block): fitted model}``) and
    ``"anomaly_models"`` (``{block: fitted Isolation Forest}``), so
    :mod:`upkeep.health.drift` and :mod:`upkeep.health.shadow` can re-score
    injected copies with the very models each block was scored with. It does
    not change any output.
    """
    key = format_dataset_id(dataset_id)
    a = assessed[assessed["dataset_id"] == key]
    if a.empty:
        raise ValueError(f"{key} is not in the assessed rows")
    if (train_rows["split"] != validation.TRAIN_SPLIT).any():
        raise ValueError("train_rows must contain training rows only")
    unknown = [p for p in parts if p not in PART_SENSORS]
    if unknown:
        raise ValueError(f"unknown parts {unknown}")

    feats, feature_check = build_features(train_rows)
    keep = ["row_id", "turbine_id", "timestamp", "eligible_fit", "eligible_calibration", "eligible_threshold",
            "is_turbine_owner"]
    frame = a.loc[a["split"] == validation.TRAIN_SPLIT, keep].merge(
        train_rows[["row_id"] + [PART_SENSORS[p] for p in parts]], on="row_id", how="left", validate="one_to_one")
    needed = sorted({f for p in parts for f in DOCUMENTED_FEATURES[p]})
    missing = [f for f in needed if f not in feats.columns]
    if missing:
        raise ValueError(f"make_features did not produce {missing}")
    frame = frame.join(feats[needed], on="row_id").sort_values(["timestamp", "row_id"], kind="stable")
    frame = frame.reset_index(drop=True)

    train_end = pd.Timestamp(train_rows["timestamp"].max())
    origins = block_origins(train_end, n_blocks)
    frame["block"] = assign_blocks(frame["timestamp"], origins, train_end)

    in_blocks = frame["eligible_calibration"] & frame["block"].between(1, n_blocks)
    rows = frame.loc[in_blocks, ["row_id", "turbine_id", "timestamp", "block", "eligible_threshold",
                                 "is_turbine_owner"]].copy()

    record = {"dataset_id": key, "train_end": validation._iso(train_end),
              "origins": [validation._iso(o) for o in origins], "feature_check": feature_check, "parts": {},
              "calibration": {}}

    # ---- out-of-sample residuals ----
    for part in parts:
        target, features = PART_SENSORS[part], DOCUMENTED_FEATURES[part]
        residual = pd.Series(np.nan, index=rows.index)
        folds = []
        for b, origin in enumerate(origins, start=1):
            fit = frame[frame["eligible_fit"] & (frame["timestamp"] < origin) & frame[target].notna()]
            pred_idx = rows.index[rows["block"] == b]
            pred = frame.loc[pred_idx]
            usable = pred[target].notna() & pred[features].notna().all(axis=1)
            info = {"block": b, "origin": validation._iso(origin), "n_fit": int(len(fit)),
                    "fit_start": validation._iso(fit["timestamp"].min()) if len(fit) else None,
                    "fit_end": validation._iso(fit["timestamp"].max()) if len(fit) else None,
                    "n_predict_rows": int(len(pred)), "n_predictable": int(usable.sum())}
            if len(fit) and not (fit["timestamp"] < origin).all():  # invariant, cannot happen
                raise AssertionError("fitting row at or after the fold origin")
            if len(fit) < min_fit_rows:
                info.update(status="skipped_too_few_fit_rows", **_stats(np.array([])))
            elif not usable.any():
                info.update(status="no_predictable_rows", **_stats(np.array([])))
            else:
                model = model_factory(part)
                model.fit(fit[features], fit[target])
                if capture is not None:
                    capture.setdefault("models", {})[(part, b)] = model
                expected = np.asarray(model.predict(pred.loc[usable, features]), dtype="float64")
                values = pred.loc[usable, target].to_numpy(dtype="float64") - expected
                values[~np.isfinite(values)] = np.nan
                residual.loc[pred.index[usable]] = values
                info.update(status="fitted", **_stats(values))
            folds.append(info)
        rows[f"residual_{part}"] = residual
        record["parts"][part] = {"target": target, "features": list(features), "folds": folds}

    # ---- calibration (noise and Isolation Forest) from preceding blocks only ----
    for part in parts:
        rows[f"noise_{part}"] = np.nan
        rows[f"z_{part}"] = np.nan
    rows["anomaly_score"] = np.nan
    residual_cols = [f"residual_{p}" for p in parts]
    for b in range(2, n_blocks + 1):
        source_blocks = list(range(max(1, b - calibration_blocks), b))
        source = rows[rows["block"].isin(source_blocks)]
        target_idx = rows.index[rows["block"] == b]
        cal = {"source_blocks": source_blocks, "noise": {}, "n_noise_rows": {}}
        for part in parts:
            values = source[f"residual_{part}"].to_numpy(dtype="float64")
            n = int(np.isfinite(values).sum())
            noise = robust_spread(values) if n >= min_calibration_rows else None
            cal["noise"][part], cal["n_noise_rows"][part] = noise, n
            if noise is not None:
                rows.loc[target_idx, f"noise_{part}"] = noise
                rows.loc[target_idx, f"z_{part}"] = rows.loc[target_idx, f"residual_{part}"] / noise
        complete = source[residual_cols].notna().all(axis=1)
        cal["n_anomaly_fit_rows"] = int(complete.sum())
        cal["anomaly_status"] = "not_requested"
        if anomaly_factory is not None and set(parts) == set(PARTS):
            if complete.sum() >= min_calibration_rows:
                fit_X = source.loc[complete, residual_cols].set_axis(list(parts), axis=1)
                anomaly = anomaly_factory()
                anomaly.fit(fit_X)
                if capture is not None:
                    capture.setdefault("anomaly_models", {})[b] = anomaly
                score_rows = rows.loc[target_idx]
                ok = score_rows[residual_cols].notna().all(axis=1)
                if ok.any():
                    X = score_rows.loc[ok, residual_cols].set_axis(list(parts), axis=1)
                    rows.loc[score_rows.index[ok], "anomaly_score"] = np.asarray(anomaly.predict_score(X), dtype="float64")
                cal["anomaly_status"] = "fitted"
            else:
                cal["anomaly_status"] = "skipped_too_few_rows"
        record["calibration"][str(b)] = cal

    z_cols = [f"z_{p}" for p in parts]
    rows["train_month"] = rows["block"] + (FIRST_TRAIN_MONTH - 1)
    rows["role"] = np.where(rows["block"] == 1, ROLE_CALIBRATION_ONLY, ROLE_EVALUATION)
    rows["threshold_use"] = (rows["eligible_threshold"] & (rows["block"] >= 2)
                             & rows[z_cols].notna().any(axis=1))
    rows.insert(0, "dataset_id", key)
    record["rows"] = int(len(rows))
    record["threshold_rows"] = int(rows["threshold_use"].sum())
    if capture is not None:
        capture["frame"] = frame
        capture.setdefault("models", {})
        capture.setdefault("anomaly_models", {})
    return rows.reset_index(drop=True), record


# ---- whole run --------------------------------------------------------------------------------

def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("pandas", "numpy", "lightgbm", "scikit-learn", "joblib"):
        try:
            from importlib.metadata import version
            out[name] = version(name)
        except Exception:
            out[name] = None
    return out


def turbine_months(n_readings: int) -> float:
    return n_readings * MINUTES_PER_READING / (24 * 60) / DAYS_PER_MONTH


def exposure_summary(table: pd.DataFrame, turbines: Iterable[str]) -> dict:
    """Threshold-use exposure per turbine (raw reading count; Phase 3 refines to alert-capable time)."""
    counts = table[table["threshold_use"]].groupby("turbine_id").size() if len(table) else pd.Series(dtype=int)
    out = {}
    for turbine in sorted(set(turbines)):
        n = int(counts.get(turbine, 0))
        out[turbine] = {"threshold_readings": n, "turbine_months": round(turbine_months(n), 3),
                        "evaluable": n > 0,
                        "note": None if n > 0 else "not evaluable: 0 healthy exposure in the evaluation window"}
    return out


def _table_hash(table: pd.DataFrame) -> str:
    cols = sorted(table.columns)
    ordered = table.sort_values(["dataset_id", "row_id"], kind="stable")[cols]
    text = ordered.to_csv(index=False, float_format="%.6f", date_format="%Y-%m-%dT%H:%M:%S")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_folds(dataset_ids: Optional[Iterable] = None, *, root: Optional[Path] = None,
              split: Optional[Tuple[pd.DataFrame, dict]] = None,
              parts: Sequence[str] = PARTS,
              model_factory: Callable = default_model_factory,
              anomaly_factory: Optional[Callable] = default_anomaly_factory,
              deployed_store=None) -> Tuple[pd.DataFrame, dict]:
    """Run every requested dataset. Returns ``(table, fold_record)``.

    The validation split is built over ALL available datasets (so copies are
    removed farm-wide) even when only some datasets are run, unless ``split``
    (``(assessed, split_record)``) is passed in.
    """
    assessed, split_record = split if split is not None else validation.build_validation_split(root=root)
    available = sorted(assessed["dataset_id"].unique(), key=dataset_number)
    ids = [format_dataset_id(d) for d in (dataset_ids if dataset_ids is not None else available)]
    unknown = [d for d in ids if d not in available]
    if unknown:
        raise ValueError(f"datasets not in the validation split: {unknown}")

    tables, datasets = [], []
    for dataset_id in sorted(ids, key=dataset_number):
        train_rows = read_training_rows(dataset_id, root)
        rows, rec = run_dataset(dataset_id, assessed, train_rows, parts=parts, model_factory=model_factory,
                                anomaly_factory=anomaly_factory)
        tables.append(rows)
        datasets.append(rec)
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

    turbines = assessed.loc[assessed["dataset_id"].isin(ids), "turbine_id"].unique()
    exposure = exposure_summary(table, turbines)
    record = {
        "schema": RECORD_SCHEMA,
        "validation_split_sha256": split_record["record_sha256"],
        "parameters": {
            "n_blocks": N_BLOCKS, "block_rule": "O_b = train_end - (7 - b) months; block b = [O_b, O_{b+1})",
            "calibration_blocks": CALIBRATION_BLOCKS, "min_fit_rows": MIN_FIT_ROWS,
            "min_calibration_rows": MIN_CALIBRATION_ROWS, "noise_estimator": "1.4826 * MAD (robust_spread)",
            "features": {p: DOCUMENTED_FEATURES[p] for p in parts}, "feature_source": FEATURE_SOURCE,
            "model_class": ".".join(MODEL_CLASS), "anomaly_class": ".".join(ANOMALY_CLASS),
            "parts": list(parts), "residual_rule": "NaN when the target or any model feature is missing (L-07)",
            "threshold_use_rule": "eligible_threshold & block >= 2 & any finite z",
        },
        "environment": _versions(),
        "deployed_feature_check": (check_deployed_features(deployed_store, ids, parts)
                                   if deployed_store is not None else "deployed models not checked"),
        "exposure": exposure,
        "pooled_exposure_turbine_months": round(sum(e["turbine_months"] for e in exposure.values()), 3),
        "not_evaluable_turbines": sorted(t for t, e in exposure.items() if not e["evaluable"]),
        "diagnostics": diagnostics(datasets, parts),
        "datasets": datasets,
        "table_sha256": _table_hash(table) if len(table) else None,
    }
    return table, record


def diagnostics(datasets: Sequence[dict], parts: Sequence[str] = PARTS) -> dict:
    """Row-weighted out-of-sample MAE per part and block, and noise per part and block (median)."""
    out = {}
    for part in parts:
        by_block = {}
        for b in range(1, N_BLOCKS + 1):
            n = sum(f["n_residuals"] for d in datasets for f in d["parts"].get(part, {}).get("folds", [])
                    if f["block"] == b and f["mae"] is not None)
            total = sum(f["mae"] * f["n_residuals"] for d in datasets for f in d["parts"].get(part, {}).get("folds", [])
                        if f["block"] == b and f["mae"] is not None)
            noises = [d["calibration"][str(b)]["noise"][part] for d in datasets
                      if str(b) in d["calibration"] and d["calibration"][str(b)]["noise"].get(part) is not None]
            by_block[str(b)] = {"oos_mae": round(total / n, 4) if n else None, "n_residuals": n,
                                "median_noise": round(float(np.median(noises)), 4) if noises else None}
        out[part] = by_block
    return out


def write_outputs(table: pd.DataFrame, record: Mapping, out_dir: Path) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / "fold_residuals.parquet"
    table.to_parquet(table_path, index=False)
    record_path = out_dir / "fold_record.json"
    record_path.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"table": table_path, "record": record_path}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SCRUM-46 rolling-origin out-of-sample residuals.",
                                     allow_abbrev=False)
    parser.add_argument("--datasets", nargs="+", help="default: every dataset in the validation split")
    parser.add_argument("--data-dir", type=Path, help="folder holding cln/ and event_info.csv (default: Data/)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="where to write fold_residuals.parquet and fold_record.json (not models_saved/)")
    args = parser.parse_args(argv)
    table, record = run_folds(args.datasets, root=args.data_dir)
    paths = write_outputs(table, record, args.output_dir)
    print(json.dumps({"outputs": {k: str(v) for k, v in paths.items()}, "rows": int(len(table)),
                      "exposure": record["exposure"], "not_evaluable_turbines": record["not_evaluable_turbines"],
                      "table_sha256": record["table_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
