"""Checks that the frozen feature list (src/upkeep/feature_list.py) still matches
the feature code, the saved feature files and the locked models.

If one of these fails, something drifted away from the frozen list. Do not
"fix" the list to match: find out what changed (see the freeze entry in DECISIONS.md).
"""
import joblib
import numpy as np
import pandas as pd
import pytest

from upkeep.feature_list import (
    ALL_FEATURES,
    GEARBOX_FEATURES,
    GENERATOR_1_FEATURES,
    GENERATOR_2_FEATURES,
)
from upkeep.features import make_features
from upkeep.paths import PROJECT_ROOT, models_dir
from upkeep.stream.model_store import FORBIDDEN_FEATURES

PARQUET_FILES = sorted((PROJECT_ROOT / "data" / "processed").glob("features_*.parquet"))
MODEL_FILES = sorted(models_dir().glob("lgbm_*.joblib"))

# Which frozen list each saved model's file name should match.
EXPECTED_BY_MODEL = {
    "lgbm_gearbox_bearing_temp_": GEARBOX_FEATURES,
    "lgbm_gearbox_oil_temp_": GEARBOX_FEATURES,
    "lgbm_generator_bearing_1_temp_": GENERATOR_1_FEATURES,
    "lgbm_generator_bearing_2_temp_": GENERATOR_2_FEATURES,
}


def test_make_features_outputs_frozen_columns():
    # Six readings 10 minutes apart: enough rows for every feature to be built.
    readings = pd.DataFrame({
        "row_id": range(6),
        "timestamp": pd.date_range("2026-01-01", periods=6, freq="10min"),
        "wind_speed_avg": np.linspace(5, 7, 6),
        "wind_speed_max": np.linspace(8, 10, 6),
        "wind_speed_std": np.ones(6),
        "grid_power_avg": np.ones(6),
        "ambient_temp": np.ones(6),
        "gearbox_bearing_temp": np.ones(6),
        "generator_bearing_1_temp": np.ones(6),
        "generator_bearing_2_temp": np.ones(6),
    })
    assert list(make_features(readings).columns) == ["row_id"] + ALL_FEATURES


def test_model_lists_are_inside_the_full_list():
    for features in (GEARBOX_FEATURES, GENERATOR_1_FEATURES, GENERATOR_2_FEATURES):
        assert set(features) <= set(ALL_FEATURES)


def test_no_forbidden_columns():
    # These columns would leak the answer (e.g. "split", "days_to_fault").
    assert not set(ALL_FEATURES) & FORBIDDEN_FEATURES


@pytest.mark.skipif(not PARQUET_FILES, reason="no data/processed/features_*.parquet files")
def test_parquet_files_match_frozen_list():
    for path in PARQUET_FILES:
        columns = list(pd.read_parquet(path).columns)
        assert columns == ["row_id"] + ALL_FEATURES, path.name


@pytest.mark.skipif(not MODEL_FILES, reason="models_saved/ not downloaded from the shared Drive")
def test_locked_models_use_frozen_list():
    checked = 0
    for path in MODEL_FILES:
        for prefix, expected in EXPECTED_BY_MODEL.items():
            if path.name.startswith(prefix):
                # Each saved model stores the column names it was trained on.
                assert joblib.load(path)["features"] == expected, path.name
                checked += 1
    assert checked > 0, "no LightGBM model files matched the expected names"
