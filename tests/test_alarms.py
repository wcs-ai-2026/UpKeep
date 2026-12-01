"""Tests for upkeep.health.alarms (SCRUM-46 Phase 3). Synthetic z-scores only."""
import numpy as np
import pandas as pd
import pytest

from upkeep.health import alarms as A
from upkeep.health.levels import GREEN, RED, YELLOW, HealthConfig, PersistenceTracker
from upkeep.parts import PARTS

CFG = HealthConfig(yellow_z=3.0, red_z=5.0, persistence_hours=1.0, max_gap_minutes=30.0)
T0 = pd.Timestamp("2023-01-01 00:00:00")
STEP = pd.Timedelta(minutes=10)


def make_rows(z, dataset="A-0", turbine="A-T1", start=T0, threshold_use=True, block=2, times=None):
    """Fold-table-shaped rows; ``z`` is a list of gearbox z values (other parts 0)."""
    n = len(z)
    ts = times if times is not None else [start + i * STEP for i in range(n)]
    df = pd.DataFrame({"dataset_id": dataset, "turbine_id": turbine, "row_id": np.arange(n), "timestamp": ts,
                       "block": block, "threshold_use": threshold_use, "anomaly_score": 0.0})
    df["z_gearbox_bearing"] = z
    for p in PARTS[1:]:
        df[f"z_{p}"] = 0.0
    return df


def red_run(n):
    return [6.0] * n


# ---- replay ---------------------------------------------------------------------------------------

def test_replay_matches_the_persistence_tracker():
    z = [0.0] * 6 + [4.0] * 8 + [6.0] * 8 + [0.0] * 3
    out = A.replay_health(make_rows(z), CFG)
    tracker = PersistenceTracker(CFG)
    expected = [tracker.update(T0 + i * STEP, {"gearbox_bearing": v, "generator_bearing_1": 0.0,
                                               "generator_bearing_2": 0.0}).health for i, v in enumerate(z)]
    assert list(out["health"]) == expected
    assert RED in expected and YELLOW in expected


def test_alert_capable_only_once_the_window_is_covered_and_resets_after_a_gap():
    times = [T0 + i * STEP for i in range(10)] + [T0 + pd.Timedelta(hours=3) + i * STEP for i in range(10)]
    out = A.replay_health(make_rows([0.0] * 20, times=times), CFG)
    capable = list(out["alert_capable"])
    assert capable[:6] == [False] * 6 and capable[6:10] == [True] * 4     # 1 h covered at the 7th reading
    assert capable[10:16] == [False] * 6 and capable[16:] == [True] * 4   # 2 h gap > 30 min restarts


def test_block_one_rows_are_not_replayed():
    rows = pd.concat([make_rows([6.0] * 10, block=1), make_rows([0.0] * 10, start=T0 + pd.Timedelta(hours=2))])
    rows["row_id"] = np.arange(len(rows))
    out = A.replay_health(rows, CFG)
    assert len(out) == 10 and (out["block"] == 2).all()


def test_duplicate_timestamps_are_skipped_and_counted():
    times = [T0 + i * STEP for i in range(10)]
    times[5] = times[4]
    rows = make_rows([0.0] * 10, times=times)
    out = A.replay_health(rows, CFG)
    assert out["skipped_duplicate_timestamp"].sum() == 2
    assert out.loc[out["skipped_duplicate_timestamp"], "health"].isna().all()
    assert A.dataset_summary(rows, CFG)["skipped_duplicate_timestamp"] == 2


def test_more_than_one_dataset_is_rejected():
    rows = pd.concat([make_rows([0.0] * 3), make_rows([0.0] * 3, dataset="A-1")])
    with pytest.raises(ValueError, match="one dataset"):
        A.replay_health(rows, CFG)


# ---- episodes ---------------------------------------------------------------------------------------

def episode_rows(gap_hours):
    """A red episode, ``gap_hours`` of green readings, then another red episode."""
    gap = int(gap_hours * 6)
    return make_rows([0.0] * 6 + red_run(12) + [0.0] * gap + red_run(12))


# Red needs 1 h of persistence, so the time between the last red reading of the first run and the
# first red reading of the second is the green gap + 1 h 10 min: 10 h -> 11 h 10 min (merged),
# 11 h -> 12 h 10 min (separate).
@pytest.mark.parametrize("gap_hours,expected", [(2, 1), (10, 1), (11, 2), (20, 2)])
def test_red_runs_less_than_12_hours_apart_are_one_episode(gap_hours, expected):
    replayed = A.replay_health(episode_rows(gap_hours), CFG)
    assert len(A.find_episodes(replayed, "red")) == expected


def test_exactly_the_merge_window_starts_a_new_episode():
    t = [T0 + i * STEP for i in range(20)]
    replayed = pd.DataFrame({"timestamp": [t[0], t[1], t[1] + pd.Timedelta(hours=12)], "row_id": [0, 1, 2],
                             "health": [RED, RED, RED], "threshold_use": True})
    assert len(A.find_episodes(replayed, "red")) == 2
    replayed.loc[2, "timestamp"] = t[1] + pd.Timedelta(hours=12) - pd.Timedelta(minutes=10)
    assert len(A.find_episodes(replayed, "red")) == 1


def test_time_with_no_readings_counts_as_separation():
    times = [T0 + i * STEP for i in range(18)] + [T0 + pd.Timedelta(hours=20) + i * STEP for i in range(18)]
    rows = make_rows([0.0] * 6 + red_run(12) + [0.0] * 6 + red_run(12), times=times)
    assert A.dataset_summary(rows, CFG)["red_episodes"] == 2


def test_alert_episodes_include_yellow():
    rows = make_rows([0.0] * 6 + [4.0] * 12 + [0.0] * 6)
    s = A.dataset_summary(rows, CFG)
    assert s["red_episodes"] == 0 and s["alert_episodes"] == 1


def test_episode_counts_only_when_it_starts_on_a_threshold_row():
    rows = make_rows([0.0] * 6 + red_run(12) + [0.0] * 6)
    rows["threshold_use"] = False                       # e.g. a duplicate owned by another dataset
    s = A.dataset_summary(rows, CFG)
    assert s["red_episodes"] == 0 and s["red_episodes_uncounted"] == 1
    assert s["alert_capable_readings"] == 0


def test_anomaly_score_has_no_effect():
    rows = make_rows([0.0] * 6 + red_run(12) + [0.0] * 6)
    base = A.dataset_summary(rows, CFG)
    rows["anomaly_score"] = 1.0
    assert A.dataset_summary(rows, CFG) == base


# ---- Poisson and bootstrap ----------------------------------------------------------------------------

@pytest.mark.parametrize("k,lo,hi", [(0, 0.0, 3.6889), (1, 0.0253, 5.5716), (5, 1.6235, 11.6683), (20, 12.2165, 30.8884)])
def test_garwood_interval_matches_reference_values(k, lo, hi):
    got = A.poisson_interval(k, 1.0)
    assert got[0] == pytest.approx(lo, abs=1e-3) and got[1] == pytest.approx(hi, abs=1e-3)
    half = A.poisson_interval(k, 2.0)
    assert half[1] == pytest.approx(hi / 2, abs=1e-3)


@pytest.mark.parametrize("k,upper", [(0, 2.9957), (1, 4.7439), (2, 6.2958), (10, 16.9622)])
def test_one_sided_upper_bound_matches_reference_values(k, upper):
    assert A.poisson_upper(k, 1.0) == pytest.approx(upper, abs=1e-3)


def test_zero_exposure_has_no_rate():
    assert A.poisson_interval(3, 0.0) == (None, None) and A.poisson_upper(0, 0.0) is None
    s = A.rate_summary(0, 0.0)
    assert s["evaluable"] is False and s["rate"] is None and s["note"] == A.NOT_EVALUABLE_NOTE


def test_cluster_bootstrap_is_deterministic_and_brackets_the_pooled_rate():
    per = {"A": (2, 5.0), "B": (0, 9.0), "C": (5, 9.0), "D": (1, 8.0), "E": (0, 0.0)}
    first, second = A.cluster_bootstrap(per), A.cluster_bootstrap(per)
    assert first == second and first["clusters"] == 4
    pooled = 8 / 31
    assert first["lower"] <= pooled <= first["upper"]
    assert A.cluster_bootstrap({"E": (0, 0.0)}) is None


# ---- report -----------------------------------------------------------------------------------------

def test_report_keeps_every_turbine_and_pools_only_evaluable_ones():
    t1 = make_rows([0.0] * 6 + red_run(12) + [0.0] * 200, dataset="A-0", turbine="A-T1")
    t2 = make_rows([0.0] * 300, dataset="A-5", turbine="A-T2")
    report = A.false_alarm_report(pd.concat([t1, t2], ignore_index=True), CFG, turbines=["A-T1", "A-T2", "A-T13"])
    assert set(report["per_turbine"]) == {"A-T1", "A-T2", "A-T13"}
    assert report["not_evaluable_turbines"] == ["A-T13"] and report["pooled_over"] == ["A-T1", "A-T2"]
    t13 = report["per_turbine"]["A-T13"]
    assert t13["red"]["evaluable"] is False and t13["red"]["rate"] is None and t13["share_of_pooled_exposure"] == 0.0
    assert report["per_turbine"]["A-T1"]["red"]["episodes"] == 1
    assert report["pooled"]["red"]["episodes"] == 1
    expected_tm = A.turbine_months((218 - 6) + (300 - 6))
    assert report["pooled"]["red"]["turbine_months"] == pytest.approx(expected_tm, abs=1e-3)
    assert report["anomaly_score_used"] is False and report["merge_hours"] == 12.0
    lo, hi = report["pooled"]["red"]["ci95"]
    assert lo <= report["pooled"]["red"]["rate"] <= hi
