"""Add the generator bearing "1 hour ago" features to readings that lack them.

SCRUM-35 retrained the generator bearing models on generator-specific lags
(``generator_bearing_1_temp_1h_ago``, ``generator_bearing_2_temp_1h_ago``).
Those columns are built by Satujan's :func:`upkeep.features.make_features`
but are not stored in ``Data/seed`` (read by replay) or ``Data/cln`` (read by
noise calibration). Without them every generator residual is ``None``.

This module does not define the lags itself: it calls ``make_features`` (used
as-is, not modified) and keeps only the lag columns, joined back by
``row_id``. On datasets 0, 10 and 25 this reproduces
``Data/processed/features_<n>.parquet`` exactly.

- Columns already present are never overwritten (precomputed data is used as
  it is).
- A lag with no reading exactly 1 hour earlier stays NaN, which later gives a
  ``None`` residual (L-07); nothing is filled in.
"""
from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd

from upkeep.features import make_features

GENERATOR_LAGS = ("generator_bearing_1_temp_1h_ago", "generator_bearing_2_temp_1h_ago")

# Columns make_features reads that the generator lags do not depend on.
OTHER_MAKE_FEATURES_INPUTS = ("wind_speed_avg", "wind_speed_max", "wind_speed_std", "grid_power_avg",
                              "ambient_temp", "gearbox_bearing_temp")


def add_generator_lags(df: pd.DataFrame, needed: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Return ``df`` with any missing generator lag columns added.

    ``needed``: only add lags in this set (e.g. a model's feature list); if
    none of them is missing, ``df`` is returned unchanged without calling
    ``make_features``. ``None`` means all generator lags.
    """
    wanted = GENERATOR_LAGS if needed is None else tuple(c for c in GENERATOR_LAGS if c in set(needed))
    missing = [c for c in wanted if c not in df.columns]
    if not missing:
        return df
    for column in ("row_id", "timestamp"):
        if column not in df.columns:
            raise ValueError(f"cannot build {missing}: readings have no {column!r} column")
    if not df["row_id"].is_unique:
        raise ValueError(f"cannot build {missing}: duplicate row_id values")

    readings = df.assign(timestamp=pd.to_datetime(df["timestamp"])).sort_values("timestamp", kind="stable")
    # SCRUM-49: make_features also reads inputs the lags never use (wind, power,
    # ambient, gearbox temperature). If one of those columns is absent, give
    # make_features a NaN column so the lags can still be built; nothing else
    # from make_features is kept, so the lag values are unchanged.
    absent = [c for c in OTHER_MAKE_FEATURES_INPUTS if c not in readings.columns]
    if absent:
        readings = readings.assign(**{c: float("nan") for c in absent})
    try:
        features = make_features(readings)
    except KeyError as exc:
        raise ValueError(f"cannot build {missing}: make_features needs column {exc}") from None
    lags = features[["row_id"] + missing]
    out = df.merge(lags, on="row_id", how="left", validate="one_to_one")
    out.index = df.index
    return out
