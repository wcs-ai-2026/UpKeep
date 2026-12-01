"""Tests for upkeep.health.shadow (SCRUM-46 Phase 5, anomaly policy P1 in shadow)."""
import json

import numpy as np
import pandas as pd
import pytest

from upkeep.health import alarms as A
from upkeep.health import drift as D
from upkeep.health import shadow as S
from upkeep.health.levels import GREEN, RED, YELLOW
from upkeep.parts import PARTS

from test_alarms import make_rows
from test_folds import MeanModel, RecordingIF, write_project


class RawIF(RecordingIF):
    """Test double with an unclipped score: mean absolute residual."""

    def raw_score(self, X):
        return np.abs(X[self.features]).mean(axis=1).to_numpy()


def with_ratio(z_gearbox, ratio, q=99.0):
    rows = make_rows(list(z_gearbox))
    rows[S.ratio_col(q)] = list(ratio)
    return rows


# ---- P1 can only raise green to yellow -----------------------------------------------------------------

def test_sustained_anomaly_turns_green_yellow_but_never_red():
    n = 60
    rows = with_ratio([0.0] * n, [5.0] * n)                  # 10 h of a very high anomaly ratio
    rep, h = S.replay_variants(rows, quantiles=(99.0,))
    assert (rep["health"] == GREEN).all()                    # P0 unchanged
    assert set(h["p99"]) == {GREEN, YELLOW} and RED not in set(h["p99"])
    assert (h["p99"].iloc[18:] == YELLOW).all()              # once 3 h are covered


def test_red_and_part_yellow_are_never_changed():
    z = [0.0] * 20 + [6.0] * 40 + [4.0] * 40
    rows = with_ratio(z, [0.0] * 100)
    rep, h = S.replay_variants(rows, quantiles=(99.0,))
    assert list(h["p99"]) == list(rep["health"])
    rows = with_ratio(z, [9.0] * 100)                        # anomaly on all the time
    rep, h = S.replay_variants(rows, quantiles=(99.0,))
    assert (h["p99"][rep["health"] == RED] == RED).all()
    assert (h["p99"][rep["health"] == YELLOW] == YELLOW).all()


def test_short_anomaly_spike_is_not_sustained():
    ratio = [0.0] * 30 + [5.0] * 12 + [0.0] * 30             # 2 h spike < 3 h persistence
    rep, h = S.replay_variants(with_ratio([0.0] * 72, ratio), quantiles=(99.0,))
    assert (h["p99"] == GREEN).all()


def test_missing_anomaly_ratio_never_alerts():
    rep, h = S.replay_variants(with_ratio([0.0] * 60, [np.nan] * 60), quantiles=(99.0,))
    assert (h["p99"] == rep["health"]).all()


# ---- raw score and calibration thresholds ------------------------------------------------------------

def test_raw_score_is_unclipped_for_the_real_isolation_forest():
    from upkeep.models.iforest import IsolationForestAnomalyModel
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(0, 1, (2000, 3)), columns=list(PARTS))
    m = IsolationForestAnomalyModel().fit(X)
    far = pd.DataFrame([[8.0, 8.0, 8.0], [20.0, 20.0, 20.0]], columns=list(PARTS))
    assert (m.predict_score(far) == 1.0).all()               # clipped scale cannot tell them apart (L6)
    raw, how = S.raw_score(m, far)
    assert how == "score_samples" and raw[1] >= raw[0] > m.score_hi
    np.testing.assert_allclose(S.raw_score(m, X)[0], -m.model.score_samples(X))


def test_raw_score_refuses_models_without_an_unclipped_score():
    m = RecordingIF().fit(pd.DataFrame({p: [0.0, 1.0] for p in PARTS}))
    with pytest.raises(TypeError):
        S.raw_score(m, pd.DataFrame({p: [0.0] for p in PARTS}))


def fold_rows():
    """Blocks 1-3, 100 rows each; residuals grow with the block."""
    parts = []
    for b, level in ((1, 1.0), (2, 2.0), (3, 50.0)):
        r = make_rows([0.0] * 100, start=pd.Timestamp("2023-01-01") + pd.Timedelta(days=30 * b), block=b)
        for i, p in enumerate(PARTS):
            r[f"residual_{p}"] = level + np.linspace(0, 1, 100) * (i + 1)
        parts.append(r)
    rows = pd.concat(parts, ignore_index=True)
    rows["row_id"] = np.arange(len(rows))
    return rows


def test_block_thresholds_use_only_preceding_blocks():
    rows = fold_rows()
    models = {b: RawIF().fit(rows[rows["block"] < b][[f"residual_{p}" for p in PARTS]].set_axis(list(PARTS), axis=1))
              for b in (2, 3)}
    out, rec = S.add_anomaly_ratios(rows, models, quantiles=(99.0,))
    src = rows[rows["block"] == 1][[f"residual_{p}" for p in PARTS]].abs().mean(axis=1)
    assert rec["2"]["source_blocks"] == [1] and rec["3"]["source_blocks"] == [1, 2]
    assert rec["2"]["thresholds"]["p99"] == pytest.approx(np.percentile(src, 99))
    changed = rows.copy()
    changed.loc[changed["block"] == 3, [f"residual_{p}" for p in PARTS]] = 1e6   # the future cannot move block 2
    _, rec2 = S.add_anomaly_ratios(changed, models, quantiles=(99.0,))
    assert rec2["2"]["thresholds"] == rec["2"]["thresholds"]
    assert out.loc[out["block"] == 1, S.ratio_col(99.0)].isna().all()       # block 1 is calibration only
    assert (out.loc[out["block"] == 3, S.ratio_col(99.0)] > 1).all()


def test_rescoring_an_untouched_copy_reproduces_the_baseline():
    rows = fold_rows()
    for p in PARTS:
        rows[f"noise_{p}"] = 2.0
        rows[f"z_{p}"] = rows[f"residual_{p}"] / 2.0
    models = {b: RawIF().fit(rows[rows["block"] < b][[f"residual_{p}" for p in PARTS]].set_axis(list(PARTS), axis=1))
              for b in (2, 3)}
    out, rec = S.add_anomaly_ratios(rows, models, quantiles=(99.0, 99.5))
    window = out[out["block"] >= 2].reset_index(drop=True)
    same = S.rescore_injected(window, window.copy(), models, rec, quantiles=(99.0, 99.5))
    for q in (99.0, 99.5):
        np.testing.assert_array_equal(same[S.ratio_col(q)].to_numpy(), window[S.ratio_col(q)].to_numpy())
    drifted = window.copy()
    drifted["z_gearbox_bearing"] += 10.0                     # +20 degC residual on the gearbox
    hot = S.rescore_injected(window, drifted, models, rec, quantiles=(99.0,))
    np.testing.assert_allclose(hot["residual_gearbox_bearing"], window["residual_gearbox_bearing"] + 20.0)
    assert (hot[S.ratio_col(99.0)] > window[S.ratio_col(99.0)]).all()


def test_capture_keeps_each_blocks_forest_without_changing_outputs(tmp_path):
    from upkeep.health import folds as F, validation as V
    root = write_project(tmp_path)
    assessed, _ = V.build_validation_split(root=root)
    kw = dict(model_factory=lambda p: MeanModel(p), anomaly_factory=RawIF)
    plain, _ = F.run_dataset("A-0", assessed, F.read_training_rows("A-0", root), **kw)
    cap = {}
    captured, _ = F.run_dataset("A-0", assessed, F.read_training_rows("A-0", root), capture=cap, **kw)
    pd.testing.assert_frame_equal(plain, captured)
    assert cap["anomaly_models"] and all(isinstance(m, RawIF) for m in cap["anomaly_models"].values())
    assert min(cap["anomaly_models"]) >= 2


# ---- end to end -----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    root = write_project(tmp_path_factory.mktemp("p5"))
    kw = dict(model_factory=lambda p: MeanModel(p), anomaly_factory=RawIF)
    state = S.precompute(root=root, n_onsets=2, **kw)
    _, p3_results, p3_report = D.run_phase3(root=root, config=S.BASE_CONFIG, n_onsets=2, **kw)
    return root, kw, state, p3_results, p3_report


def test_off_variant_reproduces_phase3_exactly(e2e):
    _, _, state, p3_results, p3 = e2e
    assert state["provenance"]["fold_table_sha256"] == p3["fold_table_sha256"]
    res = S.evaluate(state, S.OFF, state["turbines"])
    for lvl in ("red", "alert"):
        assert res["pooled"][lvl]["episodes"] == p3["false_alarms"]["pooled"][lvl]["episodes"]
        assert res["pooled"][lvl]["turbine_months"] == pytest.approx(p3["false_alarms"]["pooled"][lvl]["turbine_months"])
    off = state["trials"][state["trials"]["variant"] == S.OFF].reset_index(drop=True)
    assert len(off) == len(p3_results)
    np.testing.assert_allclose(off["days_to_red"].to_numpy(float), p3_results["days_to_red"].to_numpy(float))
    np.testing.assert_allclose(off["days_to_alert"].to_numpy(float), p3_results["days_to_alert"].to_numpy(float))


def test_red_is_identical_in_every_variant(e2e):
    _, _, state, _, _ = e2e
    tr = state["trials"]
    for v in state["variants"]:
        assert state["counts"][v] == {t: {**c, "alert": state["counts"][v][t]["alert"]}
                                      for t, c in state["counts"][S.OFF].items()}
        np.testing.assert_array_equal(tr.loc[tr["variant"] == v, "days_to_red"].to_numpy(float),
                                      tr.loc[tr["variant"] == S.OFF, "days_to_red"].to_numpy(float))
        for t in state["turbines"]:
            assert state["counts"][v][t]["alert"] >= state["counts"][S.OFF][t]["alert"]


def test_report_is_deterministic_serialisable_and_never_adopts(e2e):
    root, kw, state, _, _ = e2e
    a = S.report(state)
    b = S.report(S.precompute(root=root, n_onsets=2, **kw))
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    json.dumps(a, allow_nan=False, default=str)
    assert "NOT evaluated on locked test periods" in a["status"] and "P0" in a["status"]
    assert set(a["verdict"]["checks"]) == {"gain_at_least_5pp", "gain_bootstrap_lower_above_0",
                                           "held_out_false_yellow_or_red_within_budget", "red_unchanged",
                                           "single_part_yellow_not_lower"}
    assert a["verdict"]["checks"]["red_unchanged"] is True
    for f in a["loto"]["folds"]:
        assert f["held_out"] not in f["training_turbines"]
    assert a["loto"]["not_evaluable_turbines"] == ["A-T3"]


# ---- selection, gain and verdict on a hand-built state ----------------------------------------------------

TM = int(round(10 * 4383.36))


def toy_state(alert_p99=(5, 5, 5), multi_hits=None):
    """Three turbines x 10 turbine-months; per turbine 10 multi-part and 10 single-part trials."""
    turbines = ["A-T1", "A-T2", "A-T3"]
    variants = [S.OFF, "p99", "p99.9"]
    counts = {v: {t: {"red": 1, "alert": 3} for t in turbines} for v in variants}
    for t, k in zip(turbines, alert_p99):
        counts["p99"][t]["alert"] = k
        counts["p99.9"][t]["alert"] = 4
    multi_hits = multi_hits or {S.OFF: 3, "p99": 6, "p99.9": 4}
    rows = []
    for t in turbines:
        for v in variants:
            for i in range(10):
                rows.append({"dataset_id": t, "turbine_id": t, "onset": "x", "scenario": f"m{i}", "n_parts": 3,
                             "variant": v, "days_to_alert": 2.0 if i < multi_hits[v] else np.nan, "days_to_red": 9.0})
                rows.append({"dataset_id": t, "turbine_id": t, "onset": "x", "scenario": f"s{i}", "n_parts": 1,
                             "variant": v, "days_to_alert": 2.0 if i < 5 else np.nan, "days_to_red": 9.0})
    return {"turbines": turbines, "variants": variants, "quantiles": [99.0, 99.9], "counts": counts,
            "exposure": {t: TM for t in turbines}, "trials": pd.DataFrame(rows), "blocks": {}, "provenance": {}}


def test_selection_prefers_detection_among_feasible_percentiles():
    assert S.select_variant(toy_state(), ["A-T1", "A-T2"])["chosen"] == "p99"
    over = S.select_variant(toy_state(alert_p99=(30, 30, 30)), ["A-T1", "A-T2"])     # 3/tm > 2 budget
    assert over["chosen"] == "p99.9" and "p99" in over["rejected"]


def test_no_feasible_percentile_falls_back_to_off():
    s = toy_state(alert_p99=(30, 30, 30))
    for t in s["turbines"]:
        s["counts"]["p99.9"][t]["alert"] = 30
    assert S.select_variant(s, s["turbines"])["chosen"] == S.OFF


def test_pre_registered_criterion_passes_and_fails_as_specified():
    good = S.verdict(S.loto(toy_state()))                    # +30 pp on every turbine
    assert good["passed"] and S.loto(toy_state())["multi_part_gain"]["gain_pp"] == pytest.approx(30.0)
    small = S.verdict(S.loto(toy_state(multi_hits={S.OFF: 3, "p99": 3, "p99.9": 3})))
    assert not small["passed"] and small["checks"]["gain_at_least_5pp"] is False
    # A-T3 is noisy under p99: chosen without it, it pays 6/tm and breaks the pooled held-out budget.
    s = S.loto(toy_state(alert_p99=(5, 5, 60)))
    chosen = {f["held_out"]: f["chosen"] for f in s["folds"]}
    assert chosen == {"A-T1": "p99.9", "A-T2": "p99.9", "A-T3": "p99"}
    assert s["pooled_held_out"]["p1"]["alert"]["episodes"] == 4 + 4 + 60
    noisy = S.verdict(s)
    assert noisy["checks"]["held_out_false_yellow_or_red_within_budget"] is False and not noisy["passed"]


def test_gain_bootstrap_is_deterministic_and_needs_every_turbine_positive_for_a_positive_lower_bound():
    up = {t: (np.array([1] * 6 + [0] * 4), np.array([1] * 3 + [0] * 7)) for t in "ABC"}
    a, b = S.gain_bootstrap(up), S.gain_bootstrap(up)
    assert a == b and a["lower"] > 0
    mixed = dict(up, D=(np.zeros(10), np.ones(10)))          # one turbine loses 100 pp
    assert S.gain_bootstrap(mixed)["lower"] < 0
