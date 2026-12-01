"""Tests for upkeep.health.tuning (SCRUM-46 Phase 4)."""
import json

import numpy as np
import pandas as pd
import pytest

from upkeep.health import alarms as A
from upkeep.health import drift as D
from upkeep.health import tuning as T
from upkeep.health.levels import HealthConfig

READINGS_PER_TM = 4383.36            # 30.44 days of 10-minute readings
TEN_TM = int(round(10 * READINGS_PER_TM))


# ---- grid -------------------------------------------------------------------------------------------

def test_grid_is_the_approved_one_and_every_point_is_valid():
    g = T.grid()
    assert len(g) == 13 * 7 * 6 == 546
    assert T.YELLOW_GRID[0] == 2.0 and T.YELLOW_GRID[-1] == 5.0
    assert set(T.PERSISTENCE_GRID) == {2.0, 3.0, 4.0, 6.0, 8.0, 12.0}
    for y, r, p in g:
        assert 1.0 <= round(r - y, 2) <= 4.0
        HealthConfig(yellow_z=y, red_z=r, persistence_hours=p, max_gap_minutes=T.MAX_GAP_MINUTES)
    assert T.threshold_values(g) == tuple(round(2.0 + 0.25 * i, 2) for i in range(29))


# ---- the fast path equals the Phase 3 path ------------------------------------------------------------

def _rows():
    from test_alarms import make_rows
    rng = np.random.default_rng(3)
    z = np.concatenate([rng.normal(0, 1, 300), np.full(40, 6.0), rng.normal(0, 1, 100), np.full(30, 4.2),
                        np.full(80, 0.0), np.full(25, 7.0), rng.normal(0, 1, 200)])
    rows = make_rows(list(z))
    rows.loc[rows.index[600:650], "threshold_use"] = False
    return rows


@pytest.mark.parametrize("y,r,p", [(3.0, 5.0, 2.0), (2.5, 4.0, 3.0), (4.0, 6.5, 4.0)])
def test_counted_episodes_equal_the_phase3_episode_count(y, r, p):
    rows = _rows()
    cfg = HealthConfig(yellow_z=y, red_z=r, persistence_hours=p, max_gap_minutes=60.0)
    phase3 = A.dataset_summary(rows, cfg)
    rep = A.replay_health(rows, T._sustain_config(p))
    assert T.counted_episodes(rep, r) == phase3["red_episodes"]
    assert T.counted_episodes(rep, y) == phase3["alert_episodes"]
    assert int((rep["threshold_use"] & rep["alert_capable"]).sum()) == phase3["alert_capable_readings"]


def test_sustained_z_cut_reproduces_the_tracker_colour():
    rows = _rows()
    cfg = HealthConfig(yellow_z=3.0, red_z=5.0, persistence_hours=2.0, max_gap_minutes=60.0)
    rep = A.replay_health(rows, cfg)
    s = rep["sustained_z"]
    colour = np.where(s >= 5.0, "red", np.where(s >= 3.0, "yellow", "green"))
    scored = rep["health"].notna()
    assert (colour[scored] == rep.loc[scored, "health"]).all()


def test_detection_days_equal_the_phase3_rule():
    from test_drift import synthetic
    rows, cap = synthetic()
    onset = rows["timestamp"].iloc[2 * 144]
    sc = D.Scenario("gearbox_bearing@1", 1.0, ("gearbox_bearing",), 1.0)
    win = rows[(rows["timestamp"] >= onset - pd.Timedelta(days=1))].reset_index(drop=True)
    cfg = HealthConfig(yellow_z=3.0, red_z=5.0, persistence_hours=2.0, max_gap_minutes=60.0)
    base_h, inj_h = A.replay_health(win, cfg), A.replay_health(D.inject_window(win, cap["frame"], cap["models"], sc, onset), cfg)
    base_s = A.replay_health(win, T._sustain_config(2.0))
    inj_s = A.replay_health(D.inject_window(win, cap["frame"], cap["models"], sc, onset), T._sustain_config(2.0))
    assert T.detection_days(inj_s, base_s, onset, 5.0) == pytest.approx(D._detection_days(inj_h, base_h, onset, "red"))
    assert T.detection_days(inj_s, base_s, onset, 3.0) == pytest.approx(D._detection_days(inj_h, base_h, onset, "alert"))


def test_precompute_matches_phase3_end_to_end(tmp_path):
    from test_folds import MeanModel, RecordingIF, write_project
    root = write_project(tmp_path)
    kw = dict(model_factory=lambda p: MeanModel(p), anomaly_factory=RecordingIF)
    cfg = HealthConfig(yellow_z=3.0, red_z=5.0, persistence_hours=3.0, max_gap_minutes=60.0)
    _, results, report = D.run_phase3(root=root, config=cfg, n_onsets=2, **kw)
    cache = T.precompute(root=root, persistence=(3.0,), thresholds=(3.0, 5.0), n_onsets=2, **kw)
    assert cache.provenance["fold_table_sha256"] == report["fold_table_sha256"]
    res = T.evaluate(cache, (3.0, 5.0, 3.0), cache.turbines)
    fa = report["false_alarms"]
    for lvl in ("red", "alert"):
        assert res["pooled"][lvl]["episodes"] == fa["pooled"][lvl]["episodes"]
        assert res["pooled"][lvl]["turbine_months"] == pytest.approx(fa["pooled"][lvl]["turbine_months"])
    assert len(cache.drift_meta) == len(results)
    np.testing.assert_allclose(cache.detection[3.0][5.0], results["days_to_red"].to_numpy(dtype=float))
    np.testing.assert_allclose(cache.detection[3.0][3.0], results["days_to_alert"].to_numpy(dtype=float))


# ---- selection rules on a hand-built cache ------------------------------------------------------------

TURBINES = ["A-T1", "A-T13", "A-T2", "A-T3"]
EVALUABLE = ["A-T1", "A-T2", "A-T3"]


def toy_cache(det45_p4=(5, 5, 5, 20, 20, 20), red5=(2, 2, 2)):
    """Three turbines with 10 turbine-months each and one (A-T13) with none."""
    ps, thrs = (2.0, 4.0), (3.0, 4.0, 5.0, 6.0)
    c = T.Cache(turbines=TURBINES, persistence=ps, thresholds=thrs)
    per_thr = {3.0: (30, 30, 30), 4.0: (15, 15, 15), 5.0: red5, 6.0: (0, 0, 0)}
    for p in ps:
        c.exposure[p] = {"A-T1": TEN_TM, "A-T2": TEN_TM, "A-T3": TEN_TM, "A-T13": 0}
        c.episodes[p] = {thr: {"A-T1": v[0], "A-T2": v[1], "A-T3": v[2], "A-T13": 0} for thr, v in per_thr.items()}
    c.drift_meta = pd.DataFrame({"turbine_id": ["A-T1", "A-T1", "A-T2", "A-T2", "A-T3", "A-T3"]})
    c.detection = {
        2.0: {3.0: np.full(6, 1.0), 4.0: np.full(6, 2.0), 5.0: np.full(6, 5.0), 6.0: np.full(6, 20.0)},
        4.0: {3.0: np.full(6, 1.0), 4.0: np.full(6, 2.0), 5.0: np.array(det45_p4, float), 6.0: np.full(6, np.nan)},
    }
    return c


CONFIGS = [(3.0, 4.0, 2.0), (3.0, 5.0, 2.0), (4.0, 5.0, 2.0), (4.0, 6.0, 2.0), (4.0, 5.0, 4.0), (4.0, 6.0, 4.0)]


def test_constraints_reject_configs_over_budget():
    c = toy_cache()
    ok, why = T.feasibility(T.evaluate(c, (3.0, 5.0, 2.0), EVALUABLE))
    assert not ok and any("yellow-or-red" in w for w in why)              # 3.0/tm yellow+ > 2
    ok, why = T.feasibility(T.evaluate(c, (3.0, 4.0, 2.0), EVALUABLE))
    assert not ok and any("false-red rate" in w for w in why)             # 1.5/tm red > 0.5
    assert T.feasibility(T.evaluate(c, (4.0, 5.0, 2.0), EVALUABLE))[0]


def test_worst_single_turbine_constraint():
    c = toy_cache(red5=(11, 0, 0))                     # pooled 0.37/tm is fine, but A-T1 is 1.1/tm
    ok, why = T.feasibility(T.evaluate(c, (4.0, 5.0, 2.0), EVALUABLE))
    assert not ok and why == ["a turbine's false-red rate > 1.00"]


def test_objective_picks_most_red_detections_within_14_days():
    sel = T.select(toy_cache(), EVALUABLE, CONFIGS)
    assert sel["chosen"]["config"] == {"yellow_z": 4.0, "red_z": 5.0, "persistence_hours": 2.0}
    assert sel["n_feasible"] == 4 and sel["n_infeasible"] == 2


def test_tie_breaks_prefer_longer_persistence_then_higher_thresholds():
    c = toy_cache(det45_p4=(5, 5, 5, 5, 5, 5))         # p = 4 now detects as well as p = 2
    assert T.select(c, EVALUABLE, CONFIGS)["chosen"]["config"]["persistence_hours"] == 4.0
    c.detection[2.0][6.0] = np.full(6, 5.0)            # (4, 6, 2) now ties (4, 5, 2) on both objectives
    chosen = T.select(c, EVALUABLE, [(4.0, 5.0, 2.0), (4.0, 6.0, 2.0)])["chosen"]["config"]
    assert chosen["red_z"] == 6.0


def test_no_feasible_config_is_reported_not_invented():
    c = toy_cache()
    sel = T.select(c, EVALUABLE, [(3.0, 4.0, 2.0), (3.0, 5.0, 2.0)])
    assert sel["chosen"] is None and sel["n_feasible"] == 0
    report = T.tune(c, [(3.0, 4.0, 2.0)])
    assert report["tuned_config"] is None and report["tuned_config_sha256"] is None


# ---- leave-one-turbine-out ----------------------------------------------------------------------------

def test_loto_never_uses_the_held_out_turbine_and_keeps_t13_as_not_evaluable():
    c = toy_cache()
    out = T.loto(c, CONFIGS)
    assert [f["held_out"] for f in out["folds"]] == TURBINES
    for f in out["folds"]:
        assert f["held_out"] not in f["training_turbines"]
        assert "A-T13" not in f["training_turbines"]
    t13 = next(f for f in out["folds"] if f["held_out"] == "A-T13")
    assert t13["evaluable"] is False and t13["note"] == A.NOT_EVALUABLE_NOTE
    assert out["not_evaluable_turbines"] == ["A-T13"]
    pooled = out["pooled_held_out"]
    assert pooled["pooled_over"] == EVALUABLE
    assert pooled["red"]["episodes"] == 6 and pooled["red"]["turbine_months"] == pytest.approx(30.0, abs=0.01)
    assert out["held_out_meets_budgets"] is True


def test_held_out_turbine_can_change_the_answer_only_through_its_own_fold():
    c = toy_cache(red5=(11, 0, 0))                     # A-T1 alone breaks the worst-turbine budget at red 5
    folds = {f["held_out"]: f for f in T.loto(c, CONFIGS)["folds"]}
    assert folds["A-T1"]["chosen"]["red_z"] == 5.0     # selected without A-T1
    assert folds["A-T2"]["chosen"]["red_z"] == 6.0     # A-T1 in training forces the stricter red
    held = folds["A-T1"]["held_out_result"]["pooled"]["red"]
    assert held["episodes"] == 11 and held["rate"] == pytest.approx(1.1, abs=0.01)


def test_tune_is_deterministic_and_serialisable():
    c = toy_cache()
    a, b = T.tune(c, CONFIGS), T.tune(c, CONFIGS)
    assert a == b
    json.dumps(a, allow_nan=False, default=str)
    assert a["tuned_config"] == {"yellow_z": 4.0, "red_z": 5.0, "persistence_hours": 2.0, "max_gap_minutes": 60.0}
    assert a["anomaly_score_used"] is False and "NOT evaluated on locked test periods" in a["status"]
