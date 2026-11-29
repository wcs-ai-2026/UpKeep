"""Tests for upkeep.health.drift (SCRUM-46 Phase 3). Synthetic data and fake models."""
import numpy as np
import pandas as pd
import pytest

from upkeep.health import drift as D
from upkeep.health import folds as F
from upkeep.health.levels import HealthConfig
from upkeep.parts import PART_SENSORS, PARTS

CFG = HealthConfig(yellow_z=3.0, red_z=5.0, persistence_hours=1.0, max_gap_minutes=30.0)
T0 = pd.Timestamp("2023-01-01 00:00:00")
STEP = pd.Timedelta(minutes=10)
DAY = 144


class Constant:
    """Predicts a constant, ignoring features."""
    def __init__(self, value=50.0):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


class FollowsLag:
    """Predicts the part's own 1-hour lag (an extreme 'persistence' model)."""
    def __init__(self, lag):
        self.lag = lag

    def predict(self, X):
        return X[self.lag].to_numpy(dtype=float)


def synthetic(days=20, z=0.0):
    """Fold-table rows (block 2, noise 1, z 0) plus the matching feature frame (targets 50)."""
    n = days * DAY
    ts = [T0 + i * STEP for i in range(n)]
    rows = pd.DataFrame({"dataset_id": "A-0", "turbine_id": "A-T1", "row_id": np.arange(n), "timestamp": ts,
                         "block": 2, "threshold_use": True, "anomaly_score": np.nan})
    frame = pd.DataFrame({"row_id": np.arange(n), "timestamp": ts, "block": 2})
    for p in PARTS:
        rows[f"z_{p}"] = z
        rows[f"noise_{p}"] = 1.0
        frame[PART_SENSORS[p]] = 50.0
    for f in sorted({f for p in PARTS for f in F.DOCUMENTED_FEATURES[p]}):
        frame[f] = 50.0
    models = {(p, 2): Constant(50.0) for p in PARTS}
    return rows, {"frame": frame, "models": models}


# ---- scenarios and drift --------------------------------------------------------------------------

def test_approved_scenario_set():
    sc = D.scenarios()
    assert len(sc) == 16
    assert {s.rate for s in sc} == {0.25, 0.5, 1.0, 2.0}
    alone = [s for s in sc if len(s.parts) == 1]
    both = [s for s in sc if len(s.parts) == 3]
    assert len(alone) == 12 and all(s.per_part_rate == s.rate for s in alone)
    assert len(both) == 4 and all(s.per_part_rate == s.rate / 2 for s in both)
    assert D.RAMP_DAYS == 14 and D.HORIZONS_DAYS == (3, 7, 14)


def test_drift_amount_is_zero_before_onset_and_linear_after():
    onset = T0 + pd.Timedelta(days=2)
    ts = [onset - STEP, onset, onset + pd.Timedelta(days=1), onset + pd.Timedelta(hours=6)]
    np.testing.assert_allclose(D.drift_amount(ts, onset, 2.0), [0.0, 0.0, 2.0, 0.5])


def test_onsets_are_deterministic_and_inside_the_allowed_window():
    rows, _ = synthetic(days=30)
    a, b = D.choose_onsets(rows, 6), D.choose_onsets(rows, 6)
    assert a == b and len(a) == 6 and a == sorted(a)
    assert all(T0 + pd.Timedelta(days=1) <= o <= rows["timestamp"].max() - pd.Timedelta(days=14) for o in a)
    assert D.choose_onsets(rows, 6, seed=1) != a
    short, _ = synthetic(days=10)
    assert D.choose_onsets(short, 6) == []                      # cannot fit a 14-day ramp
    no_thr = rows.assign(threshold_use=False)
    assert D.choose_onsets(no_thr, 6) == []


# ---- injection ----------------------------------------------------------------------------------------

def test_injection_changes_only_the_drifted_part_and_only_after_onset():
    rows, cap = synthetic()
    onset = T0 + pd.Timedelta(days=3)
    sc = D.Scenario("gearbox_bearing@2", 2.0, ("gearbox_bearing",), 2.0)
    out = D.inject_window(rows, cap["frame"], cap["models"], sc, onset)
    before = rows["timestamp"] < onset
    np.testing.assert_allclose(out.loc[before, "z_gearbox_bearing"], rows.loc[before, "z_gearbox_bearing"])
    one_day = rows["timestamp"] == onset + pd.Timedelta(days=1)
    assert out.loc[one_day, "z_gearbox_bearing"].item() == pytest.approx(2.0)
    for p in PARTS[1:]:
        np.testing.assert_array_equal(out[f"z_{p}"], rows[f"z_{p}"])


def test_own_lag_feature_moves_with_the_drift():
    """A model that follows its own 1-hour lag only sees one hour of drift (T-15 concern)."""
    rows, cap = synthetic()
    cap["models"] = {(p, 2): FollowsLag(D.LAG_FEATURE[p]) for p in PARTS}
    onset = T0 + pd.Timedelta(days=3)
    sc = D.Scenario("gearbox_bearing@2.4", 2.4, ("gearbox_bearing",), 2.4)
    out = D.inject_window(rows, cap["frame"], cap["models"], sc, onset)
    late = rows["timestamp"] >= onset + pd.Timedelta(days=2)
    np.testing.assert_allclose(out.loc[late, "z_gearbox_bearing"], 2.4 / 24)     # 0.1 degC, not 4.8+


def test_missing_feature_still_gives_no_residual():
    rows, cap = synthetic()
    cap["frame"].loc[500, "ambient_temp"] = np.nan
    sc = D.Scenario("gearbox_bearing@2", 2.0, ("gearbox_bearing",), 2.0)
    out = D.inject_window(rows, cap["frame"], cap["models"], sc, T0 + pd.Timedelta(days=1))
    assert np.isnan(out.loc[500, "z_gearbox_bearing"])


# ---- detection ---------------------------------------------------------------------------------------

def test_detection_time_matches_thresholds_and_persistence():
    rows, cap = synthetic()
    res = pd.DataFrame(D.dataset_drift(rows, cap, CFG, n_onsets=2))
    tol = 1 / DAY + 1e-9
    g = res[res["scenario"] == "gearbox_bearing@2"]
    # z = 2/day * t: yellow (3) after 1.5 d, red (5) after 2.5 d, each sustained for 1 h
    assert np.allclose(g["days_to_alert"], 1.5 + 1 / 24, atol=tol)
    assert np.allclose(g["days_to_red"], 2.5 + 1 / 24, atol=tol)
    allp = res[res["scenario"] == "all_parts_half@2"]          # each part at 1 degC/day
    assert np.allclose(allp["days_to_alert"], 3 + 1 / 24, atol=tol)
    assert np.allclose(allp["days_to_red"], 5 + 1 / 24, atol=tol)
    slow = res[res["scenario"] == "gearbox_bearing@0.25"]       # z reaches 3.5 after 14 d: yellow, never red
    assert slow["days_to_red"].isna().all() and np.allclose(slow["days_to_alert"], 12 + 1 / 24, atol=tol)


def test_a_pre_existing_false_alarm_is_not_credited_as_detection():
    rows, cap = synthetic(z=6.0)                                # baseline already red everywhere
    res = pd.DataFrame(D.dataset_drift(rows, cap, CFG, n_onsets=1))
    assert res["baseline_alert_at_onset"].all()
    assert res["days_to_red"].isna().all() and res["days_to_alert"].isna().all()


def test_summary_reports_fixed_horizons():
    results = pd.DataFrame({"scenario": ["s"] * 4, "rate": 1.0, "parts": "gearbox_bearing", "turbine_id": "A-T1",
                            "days_to_alert": [1.0, 5.0, 10.0, np.nan], "days_to_red": [2.0, np.nan, np.nan, np.nan]})
    s = D.summarise(results)["s"]
    assert s["alert"] == {"within_3d": 0.25, "within_7d": 0.5, "within_14d": 0.75}
    assert s["red"] == {"within_3d": 0.25, "within_7d": 0.25, "within_14d": 0.25}
    assert s["n_onsets"] == 4


# ---- end to end with the fold engine (fake models) -------------------------------------------------------

def test_run_phase3_reuses_fold_models_without_changing_the_fold_table(tmp_path):
    from test_folds import MeanModel, RecordingIF, write_project

    root = write_project(tmp_path)
    kw = dict(model_factory=lambda p: MeanModel(p), anomaly_factory=RecordingIF)
    table, record = F.run_folds(root=root, **kw)
    t3, results, report = D.run_phase3(root=root, config=CFG, n_onsets=2, **kw)
    assert report["fold_table_sha256"] == record["table_sha256"]          # capture changed nothing
    _, results2, report2 = D.run_phase3(root=root, config=CFG, n_onsets=2, **kw)
    assert report == report2
    pd.testing.assert_frame_equal(results, results2)
    fa = report["false_alarms"]
    assert fa["not_evaluable_turbines"] == ["A-T3"]                        # whole dataset excluded
    assert report["drift"]["n_results"] == len(results) == 16 * 2 * 2      # 2 evaluable datasets x 2 onsets
    assert report["validated"] is False


def test_fold_capture_exposes_models_and_frame():
    from test_folds import MeanModel, RecordingIF, cln_dataset, events, train_of
    from upkeep.health import validation as V

    df = cln_dataset()
    assessed = V.assess_readings({0: df}, events(d0=("normal", 0)))
    plain, _ = F.run_dataset(0, assessed, train_of(df), model_factory=lambda p: MeanModel(p), anomaly_factory=RecordingIF)
    cap = {}
    captured, _ = F.run_dataset(0, assessed, train_of(df), model_factory=lambda p: MeanModel(p),
                                anomaly_factory=RecordingIF, capture=cap)
    pd.testing.assert_frame_equal(plain, captured)
    assert set(cap["models"]) == {(p, b) for p in PARTS for b in range(1, 7)}
    assert {"row_id", "block"} <= set(cap["frame"].columns)
