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

IN_SCOPE_FAULT_WORDS = ("generator bearing", "gearbox")


def label_periods(timestamps: pd.Series, fault_start: Optional[pd.Timestamp],
                  window: pd.Timedelta) -> pd.Series:
    timestamps = pd.to_datetime(timestamps)
    labels = pd.Series(HEALTHY, index=timestamps.index, dtype="object")
    if fault_start is None or pd.isna(fault_start):
        return labels
    labels[timestamps >= fault_start - window] = WARNING_WINDOW
    labels[timestamps >= fault_start] = FAULT
    return labels


def error_stats(residuals: Iterable[float]) -> dict:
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
    frame = pd.DataFrame({"positive": list(is_positive), "score": list(scores)}).dropna()
    positives = frame.loc[frame["positive"].astype(bool), "score"].to_numpy(dtype="float64")
    negatives = frame.loc[~frame["positive"].astype(bool), "score"].to_numpy(dtype="float64")
    if len(positives) == 0 or len(negatives) == 0:
        return None
    ranks = pd.Series(np.concatenate([positives, negatives])).rank(method="average").to_numpy()
    positive_rank_sum = ranks[: len(positives)].sum()
    wins = positive_rank_sum - len(positives) * (len(positives) + 1) / 2
    return float(wins / (len(positives) * len(negatives)))


def reading_period(reading: Mapping, window_days: float) -> str:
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
    text = str(fault_type).lower()
    return any(word in text for word in IN_SCOPE_FAULT_WORDS)
