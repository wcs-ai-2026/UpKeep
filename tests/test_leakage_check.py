import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from upkeep.models.linear_nbm import LinearNormalModel
from upkeep.stream.model_store import FORBIDDEN_FEATURES, ModelStore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import leakage_check

FORBIDDEN = leakage_check.forbidden_columns(ROOT / "Data")


def test_forbidden_list_covers_event_and_fault_files():
    for column in ("event_start", "event_end", "event_start_id", "event_label", "event_id",
                   "fault_timestamp", "fault_type", "status_type_id", "train_test", "status_id", "split"):
        assert column in FORBIDDEN


def test_model_store_guard_refuses_every_forbidden_column():
    assert FORBIDDEN <= FORBIDDEN_FEATURES, sorted(FORBIDDEN - FORBIDDEN_FEATURES)


@pytest.mark.parametrize("script", leakage_check.TRAIN_SCRIPTS)
def test_training_scripts_use_no_forbidden_inputs(script):
    lists = leakage_check.script_feature_lists(ROOT / script)
    targets = set(lists.pop("_targets"))
    assert lists, f"{script}: no feature list found"
    for label, features in lists.items():
        assert not set(features) & FORBIDDEN, (script, label)
        assert not set(features) & targets, (script, label)


def test_generator_script_lags_are_expanded():
    lists = leakage_check.script_feature_lists(ROOT / "train_lgbm_generator.py")
    assert "generator_bearing_1_temp_1h_ago" in lists["generator_bearing_1_temp"]
    assert "generator_bearing_2_temp_1h_ago" in lists["generator_bearing_2_temp"]


@pytest.mark.parametrize("column", ["event_start", "fault_timestamp", "row_id", "timestamp", "train_test"])
def test_model_with_new_forbidden_column_is_refused(tmp_path, column):
    X = pd.DataFrame({"wind_speed_avg": np.arange(10.0), column: np.arange(10.0)})
    model = LinearNormalModel()
    model.fit(X, X["wind_speed_avg"] + 20.0)
    model.save(tmp_path / "linear_gearbox_bearing_0.joblib")
    store = ModelStore("linear", models_root=tmp_path)
    assert store.get(0, "gearbox_bearing") is None
    assert "forbidden" in store.status(0)["gearbox_bearing"]
