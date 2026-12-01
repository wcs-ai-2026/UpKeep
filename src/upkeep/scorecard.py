"""Small helper functions for the full eval scorecard (SCRUM-67).

These functions only do maths on tables that are passed in. They do not read
or write files, so they are easy to test. ``src/full_eval.py`` uses them.

Words used here:

- residual: ``actual - expected`` temperature. Positive means the part is
  hotter than the model thought it should be.
- period: which part of a turbine's timeline a reading belongs to:
    - ``healthy``: a dataset with no fault, or a reading MORE than the
      warning window (7 days by default) before the fault starts.
    - ``warning_window``: a reading inside the warning window, just before
      the fault starts. This is when we hope to see a warning.
    - ``fault``: the fault has started.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

HEALTHY = "healthy"
WARNING_WINDOW = "warning_window"
FAULT = "fault"
PERIODS = (HEALTHY, WARNING_WINDOW, FAULT)

COLOURS = ("green", "yellow", "red")

# Fault types our temperature models are built to catch. Faults of other
# types (hydraulic, transformer) do not heat these bearings, so missing them
# is reported separately instead of being counted against the models.
IN_SCOPE_FAULT_WORDS = ("generator bearing", "gearbox")


def label_periods(timestamps: pd.Series, fault_start: Optional[pd.Timestamp],
                  window: pd.Timedelta) -> pd.Series:
    """Give every reading a period name (healthy, warning_window or fault).

    ``fault_start`` is ``None`` for a dataset with no fault: every reading is
    then healthy.
    """
    timestamps = pd.to_datetime(timestamps)
    labels = pd.Series(HEALTHY, index=timestamps.index, dtype="object")
    if fault_start is None or pd.isna(fault_start):
        return labels
    labels[timestamps >= fault_start - window] = WARNING_WINDOW
    labels[timestamps >= fault_start] = FAULT
    return labels


def error_stats(residuals: Iterable[float]) -> dict:
    """Return the number of readings, MAE, RMSE and bias for some residuals.

    - MAE (mean absolute error): the typical size of the error in deg C.
    - RMSE (root mean squared error): like MAE, but big misses count more.
    - bias: the average residual. Far from 0 means the model is always too
      hot or always too cold.

    Missing values are ignored. With no usable values the numbers are ``None``.
    """
    values = pd.Series(list(residuals), dtype="float64").dropna()
    if values.empty:
        return {"readings": 0, "mae_c": None, "rmse_c": None, "bias_c": None}
    return {
        "readings": int(len(values)),
        "mae_c": float(values.abs().mean()),
        "rmse_c": float(math.sqrt((values ** 2).mean())),
        "bias_c": float(values.mean()),
    }


def roc_auc(is_positive: Iterable[bool], scores: Iterable[float]) -> Optional[float]:
    """Chance that a random positive reading scores higher than a random negative one.

    0.5 means no better than a coin flip, 1.0 means perfect. Returns ``None``
    if there are no positives or no negatives (the number would mean nothing).
    Ties count as half, which is the usual definition.
    """
    frame = pd.DataFrame({"positive": list(is_positive), "score": list(scores)}).dropna()
    positives = frame.loc[frame["positive"].astype(bool), "score"].to_numpy(dtype="float64")
    negatives = frame.loc[~frame["positive"].astype(bool), "score"].to_numpy(dtype="float64")
    if len(positives) == 0 or len(negatives) == 0:
        return None
    # Rank all scores together (average rank for ties). The positives' ranks
    # tell us how often they beat the negatives (Mann-Whitney U).
    ranks = pd.Series(np.concatenate([positives, negatives])).rank(method="average").to_numpy()
    positive_rank_sum = ranks[: len(positives)].sum()
    wins = positive_rank_sum - len(positives) * (len(positives) + 1) / 2
    return float(wins / (len(positives) * len(negatives)))


def reading_period(reading: Mapping, window_days: float) -> str:
    """Period of one replay health reading, using its own fault fields.

    Uses the same rule as ``src/warning_summary.py``: a reading with no
    ``fault_event`` is healthy; otherwise ``days_to_fault`` decides.
    A reading with a fault but no ``days_to_fault`` is treated as ``fault``
    so it is never counted as healthy time.
    """
    if reading.get("fault_event") is None:
        return HEALTHY
    days = reading.get("days_to_fault")
    if days is None:
        return FAULT
    if days > window_days:
        return HEALTHY
    if days > 0:
        return WARNING_WINDOW
    return FAULT


def colour_mix(readings: Iterable[Mapping], window_days: float) -> pd.DataFrame:
    """Share of readings in each colour, per dataset and period.

    ``unscored`` is a reading the health system could not score (``health``
    is ``None``). Percentages add up to 100 within each row.
    """
    rows = []
    for reading in readings:
        rows.append({
            "dataset_id": reading["dataset_id"],
            "period": reading_period(reading, window_days),
            "health": reading.get("health") or "unscored",
        })
    columns = ["dataset_id", "period", "readings"] + [f"pct_{c}" for c in COLOURS + ("unscored",)]
    if not rows:
        return pd.DataFrame(columns=columns)

    table = pd.DataFrame(rows)
    out = []
    for (dataset_id, period), group in table.groupby(["dataset_id", "period"], sort=True):
        row = {"dataset_id": dataset_id, "period": period, "readings": len(group)}
        for colour in COLOURS + ("unscored",):
            row[f"pct_{colour}"] = round(100 * float((group["health"] == colour).mean()), 2)
        out.append(row)
    return pd.DataFrame(out, columns=columns)


def is_in_scope(fault_type) -> bool:
    """True if the fault type is one the temperature models are meant to catch."""
    text = str(fault_type).lower()
    return any(word in text for word in IN_SCOPE_FAULT_WORDS)


def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    """Turn a small table into Markdown text (no extra library needed)."""
    if frame.empty:
        return "_No rows._"

    def show(value):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return ""
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(show(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider] + body)
