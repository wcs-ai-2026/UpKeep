"""Leakage-safe row eligibility for SCRUM-46 validation (Phase 1).

Builds, for every reading of every cleaned dataset, the flags that decide
whether it may be used to fit models, calibrate noise / anomaly scores, or
select thresholds, and a reproducible record of the result. Phase 2 builds
rolling-origin folds from the eligible rows; nothing here fits or saves a
model, and nothing here changes health scoring, thresholds or replay.

Approved rules (SCRUM-46 methodology)
-------------------------------------
1. **Physical-reading key.** Two readings are the same physical reading only
   when ALL of these agree (column names verified against ``Data/cln``):

   ===============================  ============================
   Approved field                   Repository column
   ===============================  ============================
   timestamp                        ``timestamp``
   generator bearing 1 temperature  ``generator_bearing_1_temp``
   generator bearing 2 temperature  ``generator_bearing_2_temp``
   gearbox bearing temperature      ``gearbox_bearing_temp``
   ambient temperature              ``ambient_temp``
   wind speed                       ``wind_speed_avg``
   ===============================  ============================

   Sensor values are rounded to 3 decimal places (NumPy round-half-to-even,
   the same as ``numpy.round(x, 3)``) and the timestamp is written as
   ``YYYY-MM-DDTHH:MM:SS``. A matching timestamp alone never makes a duplicate.
   The key does not include the turbine: matching across turbines can only
   remove more rows, never fewer.
2. **Locked test rows** (``split == "prediction"``) are never eligible, and
   neither is any row in any dataset whose key matches a locked row.
3. **30-day pre-fault quarantine.** In a dataset whose event is labelled
   ``anomaly``, every reading with ``timestamp >= fault_start - 30 days`` is
   quarantined, and so is every copy of it in any dataset. ``fault_start`` is
   the T-11 fault-start reading from :func:`upkeep.stream.faults.fault_info`
   (found by ``event_start_id``, a row id, never by event timestamps).
4. **Each physical reading counts once per turbine** for threshold selection:
   among eligible rows of one turbine sharing a key, exactly one (the
   "owner") is threshold-eligible. Fitting and calibration are per dataset
   (T-07, L-12), so every eligible row of a dataset stays fit/calibration
   eligible for that dataset's own models.

Missing values
--------------
- A non-finite sensor value (NaN, inf) is written as ``NA`` in the key, so two
  readings only share a key when the same sensors are missing and every other
  field agrees. Unrelated readings with missing values are never merged just
  because something is missing.
- A reading with no valid timestamp, or with all five key sensors missing, is
  **unkeyable**: it cannot be proven not to be a copy of a locked reading, so
  it is never eligible.
- Exclusion is propagated conservatively for partial keys: a row is a copy of a
  locked/quarantined row when the timestamps match and every sensor present in
  BOTH rows agrees, even if one of them is missing a value the other has.

Unavailable fault start (Lead decision, SCRUM-46)
-------------------------------------------------
For some ``anomaly`` datasets (currently A-45 and A-84) no reading exists at
or after ``event_start_id``, so the fault start is not in the data and no
30-day boundary can be established. No fault start is ever inferred (for
example from the last reading). Policies:

- ``"quarantine_dataset"`` (default, the decided policy): every reading of the
  dataset is excluded from fitting, calibration and threshold selection with
  reason ``fault_start_unavailable``. Its readings still count as quarantined,
  so identical copies in other datasets are removed too (approved rule 3).
- ``"error"``: raise instead.

Exclusion reasons
-----------------
Every row gets exactly one ``exclusion_reason`` (``None`` when eligible),
taken from the first matching flag in :data:`EXCLUSION_PRECEDENCE`. The
individual flags are kept too, so overlaps stay auditable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from upkeep.ids import dataset_number, format_dataset_id, format_turbine_id
from upkeep.paths import data_dir
from upkeep.stream.faults import ANOMALY_LABEL, fault_info, load_events

RECORD_SCHEMA = "upkeep.health.validation/split-record/1"

# Approved field -> repository column (verified against Data/cln headers).
PHYSICAL_KEY_FIELDS: Dict[str, str] = {
    "timestamp": "timestamp",
    "generator bearing 1 temperature": "generator_bearing_1_temp",
    "generator bearing 2 temperature": "generator_bearing_2_temp",
    "gearbox bearing temperature": "gearbox_bearing_temp",
    "ambient temperature": "ambient_temp",
    "wind speed": "wind_speed_avg",
}
TIMESTAMP_COLUMN = "timestamp"
KEY_SENSOR_COLUMNS: Tuple[str, ...] = tuple(c for c in PHYSICAL_KEY_FIELDS.values() if c != TIMESTAMP_COLUMN)
KEY_DECIMALS = 3
KEY_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S"
MISSING_TOKEN = "NA"
KEY_SEPARATOR = "|"

QUARANTINE_DAYS = 30
TRAIN_SPLIT = "train"
TEST_SPLIT = "prediction"
NORMAL_STATUS = 0

ID_COLUMNS: Tuple[str, ...] = ("row_id", "turbine_id", "split", "status_id")
REQUIRED_COLUMNS: Tuple[str, ...] = (TIMESTAMP_COLUMN,) + ID_COLUMNS + KEY_SENSOR_COLUMNS

KEY_COMPLETE = "complete"
KEY_PARTIAL = "partial"
KEY_UNKEYABLE = "unkeyable"

UNKNOWN_FAULT_START_POLICIES = ("quarantine_dataset", "error")
DEFAULT_UNKNOWN_FAULT_START = "quarantine_dataset"
BASIS_NO_FAULT = "no_recorded_fault"
BASIS_DATA = "fault_start_reading"
BASIS_WHOLE = "fault_start_unavailable"
FAULT_START_UNAVAILABLE = "fault_start_unavailable"

# Flag column -> exclusion reason, in precedence order.
EXCLUSION_PRECEDENCE: Tuple[Tuple[str, str], ...] = (
    ("is_locked", "locked_test"),
    ("is_unknown_split", "unknown_split"),
    ("is_unkeyable", "unkeyable"),
    ("is_status_not_normal", "status_not_normal"),
    ("is_fault_start_unavailable", FAULT_START_UNAVAILABLE),
    ("is_quarantined", "pre_fault_quarantine"),
    ("is_copy_of_locked", "copy_of_locked"),
    ("is_copy_of_quarantined", "copy_of_quarantined"),
)
FLAG_COLUMNS: Tuple[str, ...] = tuple(flag for flag, _ in EXCLUSION_PRECEDENCE)
MASK_COLUMNS: Tuple[str, ...] = ("eligible_fit", "eligible_calibration", "eligible_threshold", "locked_test")
OWNER_RULE = "lowest dataset number, then original file order"


# ---- physical-reading keys ----------------------------------------------------------------

def check_columns(df: pd.DataFrame, required: Sequence[str] = REQUIRED_COLUMNS) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"readings are missing required column(s) {missing}")


def _milli_units(values: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(int64 value * 10**KEY_DECIMALS, finite mask)``; non-finite -> mask False."""
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    finite = np.isfinite(numbers)
    scaled = np.zeros(len(numbers), dtype="int64")
    # np.round(x, d) is rint(x * 10**d) / 10**d, so this is the same rounding as np.round(x, 3).
    scaled[finite] = np.rint(numbers[finite] * 10 ** KEY_DECIMALS).astype("int64")
    return scaled, finite


def physical_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Build the approved physical-reading key for each row of ``df``.

    Returns a frame with the same index and columns ``physical_key`` (``None``
    when unkeyable), ``key_status`` and ``key_missing_sensors``.
    """
    check_columns(df, (TIMESTAMP_COLUMN,) + KEY_SENSOR_COLUMNS)
    ts = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce")
    has_ts = ts.notna().to_numpy()
    parts = [ts.dt.strftime(KEY_TIMESTAMP_FORMAT).fillna(MISSING_TOKEN).to_numpy(dtype=object)]
    present = np.zeros((len(df), len(KEY_SENSOR_COLUMNS)), dtype=bool)
    for i, column in enumerate(KEY_SENSOR_COLUMNS):
        scaled, finite = _milli_units(df[column])
        present[:, i] = finite
        text = scaled.astype(str).astype(object)
        text[~finite] = MISSING_TOKEN
        parts.append(text)
    key = parts[0]
    for text in parts[1:]:
        key = key + KEY_SEPARATOR + text
    n_present = present.sum(axis=1)
    keyable = has_ts & (n_present > 0)
    status = np.where(~keyable, KEY_UNKEYABLE, np.where(n_present == len(KEY_SENSOR_COLUMNS), KEY_COMPLETE, KEY_PARTIAL))
    key = np.where(keyable, key, None)
    missing = len(KEY_SENSOR_COLUMNS) - n_present
    return pd.DataFrame(
        {"physical_key": key, "key_status": status, "key_missing_sensors": missing.astype("int64")},
        index=df.index,
    )


def _key_fields(key: str) -> Tuple[str, Tuple[Optional[str], ...]]:
    ts, *values = key.split(KEY_SEPARATOR)
    return ts, tuple(None if v == MISSING_TOKEN else v for v in values)


def _loosely_equal(a: Tuple[Optional[str], ...], b: Tuple[Optional[str], ...]) -> bool:
    """True when every sensor present in both agrees (at least one must be shared)."""
    shared = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    return bool(shared) and all(x == y for x, y in shared)


def copies_of(keys: pd.Series, statuses: pd.Series, protected: pd.Series) -> pd.Series:
    """Rows (not themselves protected) that are copies of a protected row.

    Complete keys match exactly. Whenever a partial key is involved, the
    conservative loose rule applies (same timestamp, every sensor present in
    both rows agrees). Unkeyable rows neither match nor propagate.
    """
    keys = keys.where(statuses != KEY_UNKEYABLE)
    protected = protected.fillna(False).astype(bool)
    protected_keys = set(keys[protected & keys.notna()])
    hit = keys.isin(protected_keys) & ~protected

    partial = (statuses == KEY_PARTIAL) & keys.notna()
    if partial.any():
        by_ts: Dict[str, List[Tuple[object, Tuple[Optional[str], ...], bool]]] = {}
        partial_ts = {_key_fields(k)[0] for k in keys[partial]}
        keyed = keys[keys.notna()]
        prefix = keyed.str.split(KEY_SEPARATOR, n=1).str[0]
        for idx, key in keyed[prefix.isin(partial_ts)].items():
            ts, values = _key_fields(key)
            by_ts.setdefault(ts, []).append((idx, values, bool(protected.loc[idx])))
        extra = set()
        for idx in keys.index[partial]:
            ts, values = _key_fields(keys.loc[idx])
            for other, other_values, other_protected in by_ts.get(ts, []):
                if other == idx or not _loosely_equal(values, other_values):
                    continue
                if protected.loc[idx] and not other_protected:
                    extra.add(other)
                elif other_protected and not protected.loc[idx]:
                    extra.add(idx)
        if extra:
            hit = hit | keys.index.isin(list(extra))
    return pd.Series(np.asarray(hit, dtype=bool), index=keys.index)


def duplicate_groups(assessed: pd.DataFrame, by: Sequence[str] = ("turbine_id",)) -> pd.DataFrame:
    """Rows whose exact key (and ``by`` columns) occur more than once.

    ``by=()`` finds duplicates across the whole farm. Unkeyable rows are skipped.
    """
    keyed = assessed[assessed["physical_key"].notna()]
    cols = list(by) + ["physical_key"]
    dup = keyed.duplicated(cols, keep=False)
    return keyed.loc[dup].sort_values(cols + ["dataset_number", "source_order"], kind="stable")


# ---- fault starts and quarantine ------------------------------------------------------------

def _fault_window(dataset_id: str, readings: pd.DataFrame, events: pd.DataFrame,
                  quarantine_days: float, unknown_fault_start: str) -> dict:
    """Return the dataset's fault start, quarantine start and how it was obtained."""
    info = fault_info(dataset_id, readings, events)
    label = str(events.loc[dataset_number(dataset_id), "event_label"]).strip().lower()
    delta = pd.Timedelta(days=quarantine_days)
    if label != ANOMALY_LABEL:
        return dict(event_label=label, fault_start=None, quarantine_start=None, fault_start_basis=BASIS_NO_FAULT)
    if info.fault_start is not None and pd.notna(info.fault_start):
        start = pd.Timestamp(info.fault_start)
        return dict(event_label=label, fault_start=start, quarantine_start=start - delta, fault_start_basis=BASIS_DATA)
    if unknown_fault_start == "quarantine_dataset":
        return dict(event_label=label, fault_start=None, quarantine_start=None, fault_start_basis=BASIS_WHOLE)
    raise ValueError(
        f"{dataset_id} is labelled '{ANOMALY_LABEL}' but has no reading at or after its event_start_id, so its "
        f"fault start is unknown (unknown_fault_start='error')."
    )


# ---- assessment -------------------------------------------------------------------------------

def _prepare(dataset_id, df: pd.DataFrame) -> pd.DataFrame:
    check_columns(df)
    key = format_dataset_id(dataset_id)
    if not df["row_id"].is_unique:
        raise ValueError(f"{key} has duplicate row_id values")
    turbines = pd.unique(df["turbine_id"].dropna())
    if len(turbines) != 1 or df["turbine_id"].isna().any():
        raise ValueError(f"{key} must contain exactly one turbine, found {list(turbines)}")
    out = pd.DataFrame({
        "dataset_id": key,
        "dataset_number": dataset_number(key),
        "turbine_id": format_turbine_id(turbines[0]),
        "source_index": df.index.to_numpy(),
        "source_order": np.arange(len(df), dtype="int64"),
        "row_id": df["row_id"].to_numpy(),
        "timestamp": pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce").to_numpy(),
        "split": df["split"].to_numpy(dtype=object),
        "status_id": pd.to_numeric(df["status_id"], errors="coerce").to_numpy(),
    })
    keys = physical_keys(df.reset_index(drop=True))
    return pd.concat([out, keys.reset_index(drop=True)], axis=1)


def assess_readings(frames: Mapping[object, pd.DataFrame], events: pd.DataFrame, *,
                    quarantine_days: float = QUARANTINE_DAYS,
                    unknown_fault_start: str = DEFAULT_UNKNOWN_FAULT_START) -> pd.DataFrame:
    """Flag every reading of every dataset and derive the eligibility masks.

    ``frames`` maps dataset ids (``0``, ``"A-0"``) to that dataset's FULL
    cleaned readings (all splits). ``events`` is :func:`load_events` output.
    Returns one row per input row, ordered by dataset number then file order,
    with the original index in ``source_index``.
    """
    if unknown_fault_start not in UNKNOWN_FAULT_START_POLICIES:
        raise ValueError(f"unknown_fault_start must be one of {UNKNOWN_FAULT_START_POLICIES}")
    if not (isinstance(quarantine_days, (int, float)) and math.isfinite(quarantine_days) and quarantine_days >= 0):
        raise ValueError("quarantine_days must be a non-negative number")
    if not frames:
        raise ValueError("no datasets given")
    ids = [format_dataset_id(d) for d in frames]
    if len(set(ids)) != len(ids):
        raise ValueError("each dataset may be given only once")

    parts = []
    for dataset_id, df in sorted(frames.items(), key=lambda kv: dataset_number(kv[0])):
        prepared = _prepare(dataset_id, df)
        window = _fault_window(prepared["dataset_id"].iloc[0], prepared[["row_id", "timestamp"]], events,
                               quarantine_days, unknown_fault_start)
        for name, value in window.items():
            if name in ("fault_start", "quarantine_start"):  # typed, so concat never sees all-None columns
                prepared[name] = pd.Series(pd.NaT if value is None else pd.Timestamp(value),
                                           index=prepared.index, dtype="datetime64[ns]")
            else:
                prepared[name] = value
        parts.append(prepared)
    a = pd.concat(parts, ignore_index=True)

    a["is_locked"] = a["split"].eq(TEST_SPLIT)
    a["is_unknown_split"] = ~a["split"].isin([TRAIN_SPLIT, TEST_SPLIT])
    a["is_unkeyable"] = a["key_status"].eq(KEY_UNKEYABLE)
    a["is_status_not_normal"] = ~a["status_id"].eq(NORMAL_STATUS)
    anomaly = a["event_label"].eq(ANOMALY_LABEL)
    whole = a["fault_start_basis"].eq(BASIS_WHOLE)
    qstart = pd.to_datetime(a["quarantine_start"])
    a["is_fault_start_unavailable"] = anomaly & whole
    a["is_quarantined"] = anomaly & (whole | (a["timestamp"].notna() & qstart.notna() & (a["timestamp"] >= qstart)))
    a["is_copy_of_locked"] = copies_of(a["physical_key"], a["key_status"], a["is_locked"])
    a["is_copy_of_quarantined"] = copies_of(a["physical_key"], a["key_status"], a["is_quarantined"])
    # Audit only (already excluded as copy_of_quarantined): copies of fault-start-unavailable datasets.
    a["is_copy_of_fault_start_unavailable"] = copies_of(a["physical_key"], a["key_status"],
                                                        a["is_fault_start_unavailable"])

    reason = pd.Series(None, index=a.index, dtype=object)
    for flag, label in reversed(EXCLUSION_PRECEDENCE):
        reason[a[flag]] = label
    a["exclusion_reason"] = reason
    eligible = reason.isna() & a["split"].eq(TRAIN_SPLIT)
    a["healthy_eligible"] = eligible

    owner = pd.Series(False, index=a.index)
    pool = a[eligible].sort_values(["turbine_id", "physical_key", "dataset_number", "source_order"], kind="stable")
    owner[pool.index[~pool.duplicated(["turbine_id", "physical_key"], keep="first")]] = True
    a["is_turbine_owner"] = owner

    a["eligible_fit"] = eligible
    a["eligible_calibration"] = eligible
    a["eligible_threshold"] = eligible & owner
    a["locked_test"] = a["is_locked"]
    return a


# ---- split record ----------------------------------------------------------------------------

def _iso(value) -> Optional[str]:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return pd.Timestamp(value).strftime(KEY_TIMESTAMP_FORMAT)


def _sha256_lines(lines: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _counts(series: pd.Series) -> Dict[str, int]:
    return {str(k): int(v) for k, v in sorted(series.value_counts(dropna=False).items(), key=lambda kv: str(kv[0]))}


def _row_ids_hash(df: pd.DataFrame, mask: pd.Series) -> str:
    return _sha256_lines(str(r) for r in sorted(df.loc[mask, "row_id"].tolist()))


def _content_hash(df: pd.DataFrame) -> str:
    rows = df.sort_values("row_id", kind="stable")
    return _sha256_lines(
        f"{r}|{s}|{_iso(t)}|{k}" for r, s, t, k in
        zip(rows["row_id"], rows["split"], rows["timestamp"], rows["physical_key"])
    )


def parameters(quarantine_days: float = QUARANTINE_DAYS,
               unknown_fault_start: str = DEFAULT_UNKNOWN_FAULT_START) -> dict:
    return {
        "physical_key_fields": dict(PHYSICAL_KEY_FIELDS),
        "key_decimals": KEY_DECIMALS,
        "key_rounding": "numpy round-half-to-even (np.round)",
        "key_timestamp_format": KEY_TIMESTAMP_FORMAT,
        "key_includes_turbine": False,
        "missing_value_policy": "non-finite sensor -> 'NA' token; no timestamp or all key sensors missing -> unkeyable, never eligible",
        "copy_rule": "complete keys match exactly; partial keys match when timestamps agree and all sensors present in both agree",
        "quarantine_days": quarantine_days,
        "quarantine_rule": "anomaly datasets: timestamp >= fault_start - quarantine_days (fault_start per T-11, by event_start_id)",
        "unknown_fault_start": unknown_fault_start,
        "unknown_fault_start_rule": "fault start never inferred; quarantine_dataset excludes the whole dataset "
                                    "(reason fault_start_unavailable) and its copies elsewhere",
        "exclusion_precedence": [label for _, label in EXCLUSION_PRECEDENCE],
        "threshold_owner_rule": OWNER_RULE,
        "fit_and_calibration": "per dataset; all healthy-eligible rows of the dataset",
    }


def split_record(assessed: pd.DataFrame, *, quarantine_days: float = QUARANTINE_DAYS,
                 unknown_fault_start: str = DEFAULT_UNKNOWN_FAULT_START,
                 file_hashes: Optional[Mapping[str, str]] = None) -> dict:
    """Deterministic, JSON-ready summary of an :func:`assess_readings` result.

    Contains no creation time, so identical inputs give an identical record and
    an identical ``record_sha256``.
    """
    datasets = []
    for dataset_id, d in assessed.groupby("dataset_number", sort=True):
        d = d.sort_values("source_order", kind="stable")
        did = d["dataset_id"].iloc[0]
        train = d[d["split"].eq(TRAIN_SPLIT)]
        test = d[d["split"].eq(TEST_SPLIT)]
        keyed = d[d["physical_key"].notna()]
        entry = {
            "dataset_id": did,
            "turbine_id": d["turbine_id"].iloc[0],
            "event_label": d["event_label"].iloc[0],
            "fault_start": _iso(d["fault_start"].iloc[0]),
            "fault_start_basis": d["fault_start_basis"].iloc[0],
            "quarantine_start": _iso(d["quarantine_start"].iloc[0]),
            "train_start": _iso(train["timestamp"].min()) if len(train) else None,
            "train_end": _iso(train["timestamp"].max()) if len(train) else None,
            "test_start": _iso(test["timestamp"].min()) if len(test) else None,
            "test_end": _iso(test["timestamp"].max()) if len(test) else None,
            "rows": int(len(d)),
            "rows_by_split": _counts(d["split"].astype(str)),
            "key_status": _counts(d["key_status"]),
            "within_dataset_duplicate_keys": int(keyed.duplicated("physical_key", keep="first").sum()),
            "flags": {flag: int(d[flag].sum()) for flag in FLAG_COLUMNS},
            "exclusion_reasons": _counts(d["exclusion_reason"].fillna("eligible")),
            "healthy_eligible": int(d["healthy_eligible"].sum()),
            "non_owner_duplicates": int((d["healthy_eligible"] & ~d["is_turbine_owner"]).sum()),
            "masks": {m: int(d[m].sum()) for m in MASK_COLUMNS},
            "content_sha256": _content_hash(d),
            "mask_row_ids_sha256": {m: _row_ids_hash(d, d[m]) for m in MASK_COLUMNS},
        }
        if file_hashes is not None and did in file_hashes:
            entry["source_file_sha256"] = file_hashes[did]
        if d["is_fault_start_unavailable"].any():
            entry["dataset_excluded"] = {
                "reason": FAULT_START_UNAVAILABLE,
                "rows_excluded": int(d["is_fault_start_unavailable"].sum()),
                "rows_in_dataset": int(len(d)),
            }
        datasets.append(entry)

    unavailable = assessed["is_fault_start_unavailable"]
    copies = assessed["is_copy_of_fault_start_unavailable"]
    excluded_datasets = {
        "reason": FAULT_START_UNAVAILABLE,
        "datasets": sorted(assessed.loc[unavailable, "dataset_id"].unique().tolist(), key=dataset_number),
        "rows_excluded": int(unavailable.sum()),
        "copies_excluded_in_other_datasets": int(copies.sum()),
        "copies_by_dataset": {k: int(n) for k, n in sorted(
            assessed.loc[copies].groupby("dataset_id").size().items(), key=lambda kv: dataset_number(kv[0]))},
    }

    keyed = assessed[assessed["physical_key"].notna()]
    per_key_turbines = keyed.groupby("physical_key")["turbine_id"].nunique()
    record = {
        "schema": RECORD_SCHEMA,
        "parameters": parameters(quarantine_days, unknown_fault_start),
        "totals": {
            "datasets": len(datasets),
            "rows": int(len(assessed)),
            "unique_physical_keys": int(keyed["physical_key"].nunique()),
            "keys_shared_across_turbines": int((per_key_turbines > 1).sum()),
            "locked_keys": int(keyed.loc[keyed["is_locked"], "physical_key"].nunique()),
            "quarantined_keys": int(keyed.loc[keyed["is_quarantined"], "physical_key"].nunique()),
            "exclusion_reasons": _counts(assessed["exclusion_reason"].fillna("eligible")),
            "flags": {flag: int(assessed[flag].sum()) for flag in FLAG_COLUMNS},
            "masks": {m: int(assessed[m].sum()) for m in MASK_COLUMNS},
        },
        "excluded_datasets": excluded_datasets,
        "datasets": datasets,
    }
    record["record_sha256"] = hashlib.sha256(_canonical_json(record).encode("utf-8")).hexdigest()
    return record


def _canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def write_split_record(record: Mapping, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


# ---- loading ---------------------------------------------------------------------------------

def cleaned_path(dataset_id, root: Optional[Path] = None) -> Path:
    return Path(root or data_dir()) / "cln" / f"{dataset_number(dataset_id)}_cln.csv"


def available_datasets(root: Optional[Path] = None) -> List[str]:
    folder = Path(root or data_dir()) / "cln"
    numbers = sorted(int(p.name.split("_")[0]) for p in folder.glob("*_cln.csv") if p.name.split("_")[0].isdigit())
    return [format_dataset_id(n) for n in numbers]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_cleaned_readings(dataset_ids: Optional[Iterable] = None, root: Optional[Path] = None
                          ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Read only the columns needed here from ``cln/<n>_cln.csv``; also hash each file."""
    ids = [format_dataset_id(d) for d in (dataset_ids if dataset_ids is not None else available_datasets(root))]
    frames, hashes = {}, {}
    for dataset_id in ids:
        path = cleaned_path(dataset_id, root)
        if not path.is_file():
            raise FileNotFoundError(f"No cleaned data for {dataset_id}: {path}")
        header = pd.read_csv(path, sep=";", nrows=0).columns
        check_columns(pd.DataFrame(columns=header))
        frames[dataset_id] = pd.read_csv(path, sep=";", usecols=list(REQUIRED_COLUMNS))
        hashes[dataset_id] = file_sha256(path)
    return frames, hashes


def build_validation_split(dataset_ids: Optional[Iterable] = None, *, root: Optional[Path] = None,
                           events: Optional[pd.DataFrame] = None, quarantine_days: float = QUARANTINE_DAYS,
                           unknown_fault_start: str = DEFAULT_UNKNOWN_FAULT_START) -> Tuple[pd.DataFrame, dict]:
    """Load cleaned datasets, assess them, and return ``(assessed_rows, split_record)``."""
    frames, hashes = load_cleaned_readings(dataset_ids, root)
    if events is None:
        events = load_events(Path(root or data_dir()) / "event_info.csv")
    assessed = assess_readings(frames, events, quarantine_days=quarantine_days,
                               unknown_fault_start=unknown_fault_start)
    record = split_record(assessed, quarantine_days=quarantine_days, unknown_fault_start=unknown_fault_start,
                          file_hashes=hashes)
    return assessed, record


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the SCRUM-46 validation split record.", allow_abbrev=False)
    parser.add_argument("--datasets", nargs="+", help="default: every cln/<n>_cln.csv")
    parser.add_argument("--data-dir", type=Path, help="folder holding cln/ and event_info.csv (default: Data/)")
    parser.add_argument("--unknown-fault-start", choices=UNKNOWN_FAULT_START_POLICIES,
                        default=DEFAULT_UNKNOWN_FAULT_START)
    parser.add_argument("--output", type=Path, required=True, help="where to write the JSON split record")
    args = parser.parse_args(argv)
    _, record = build_validation_split(args.datasets, root=args.data_dir,
                                       unknown_fault_start=args.unknown_fault_start)
    write_split_record(record, args.output)
    print(json.dumps({"output": str(args.output), "record_sha256": record["record_sha256"],
                      **record["totals"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
