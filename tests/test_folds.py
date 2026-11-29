"""Tests for upkeep.health.folds (SCRUM-46 Phase 2). Synthetic data; fake models except one smoke test."""
import ast
import json

import numpy as np
import pandas as pd
import pytest

from upkeep.features import make_features
from upkeep.health import folds as F
from upkeep.health import validation as V
from upkeep.health.noise import robust_spread
from upkeep.parts import PARTS
from upkeep.paths import PROJECT_ROOT

T0 = pd.Timestamp("2022-01-01 00:00:00")
STEP = pd.Timedelta(minutes=10)
PER_DAY = 144


def cln_dataset(n_days=220, turbine=1, test_days=10, offset=0.0, seed=0, encode_row_id=True, gear_offset=0.0):
    """Cleaned-file-shaped dataset with precomputed feature columns (as Data/cln has)."""
    rng = np.random.default_rng(seed)
    n = n_days * PER_DAY
    i = np.arange(n)
    ws = 6.0 + offset + 2 * np.sin(i / 300) + rng.normal(0, 0.3, n)
    amb = 10.0 + offset + 5 * np.sin(i / 4000) + rng.normal(0, 0.2, n)
    df = pd.DataFrame({
        "timestamp": T0 + i * STEP,
        "turbine_id": turbine,
        "row_id": i,
        "split": np.where(i < n - test_days * PER_DAY, "train", "prediction"),
        "status_id": 0,
        "wind_speed_avg": ws.round(3),
        "wind_speed_max": (ws * 1.3).round(3),
        "wind_speed_std": np.full(n, 0.5),
        "grid_power_avg": (ws / 12).round(3),
        "ambient_temp": amb.round(3),
        "gearbox_bearing_temp": i.astype(float) + gear_offset if encode_row_id else (50 + 2 * ws + 0.3 * amb + rng.normal(0, 0.5, n)).round(3),
        "generator_bearing_1_temp": (40 + offset + ws + rng.normal(0, 0.5, n)).round(3),
        "generator_bearing_2_temp": (41 + offset + ws + rng.normal(0, 0.5, n)).round(3),
    })
    feats = make_features(df)
    for col in F.CLN_FEATURE_COLUMNS:
        df[col] = feats[col].to_numpy()
    return df


def refresh_cln(df):
    """Recompute training rows' precomputed feature columns after a test edits sensor values."""
    train = df[df["split"] == "train"].sort_values("timestamp", kind="stable")
    feats = make_features(train).set_index("row_id")
    is_train = df["split"] == "train"
    for col in F.CLN_FEATURE_COLUMNS:
        df.loc[is_train, col] = df.loc[is_train, "row_id"].map(feats[col]).to_numpy()
    return df


def events(**specs):
    rows = [{"event_id": int(k[1:]), "event_label": lab, "event_start_id": s} for k, (lab, s) in specs.items()]
    return pd.DataFrame(rows).set_index("event_id")


def train_of(df):
    t = df[df["split"] == "train"].copy()
    t["timestamp"] = pd.to_datetime(t["timestamp"])
    return t


class MeanModel:
    """Predicts the mean training target; records every fit."""
    fits = []

    def __init__(self, part="?"):
        self.part = part

    def fit(self, X, y):
        MeanModel.fits.append({"part": self.part, "y": np.asarray(y, dtype=float), "features": list(X.columns)})
        self.mean = float(np.mean(y))

    def predict(self, X):
        return np.full(len(X), self.mean)


class RecordingIF:
    fits = []

    def fit(self, X, y=None):
        RecordingIF.fits.append(X.copy())
        self.features = list(X.columns)
        return self

    def predict_score(self, X):
        return np.clip(np.abs(X[self.features]).mean(axis=1).to_numpy() / 100.0, 0, 1)


@pytest.fixture(autouse=True)
def _reset():
    MeanModel.fits.clear()
    RecordingIF.fits.clear()


def run_one(df, ev, dataset=0, frames=None, **kw):
    frames = frames or {dataset: df}
    assessed = V.assess_readings(frames, ev)
    kw.setdefault("model_factory", lambda part: MeanModel(part))
    kw.setdefault("anomaly_factory", RecordingIF)
    rows, rec = F.run_dataset(dataset, assessed, train_of(frames[dataset]), **kw)
    return rows, rec, assessed


# ---- configuration matches the teammates' scripts (read, never imported or changed) ---------

def _list_literal(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


def test_documented_features_match_the_training_scripts():
    gearbox = PROJECT_ROOT / "train_lgbm_gearbox.py"
    generator = PROJECT_ROOT / "train_lgbm_generator.py"
    if not (gearbox.is_file() and generator.is_file()):
        pytest.skip("training scripts not available")
    assert F.DOCUMENTED_FEATURES["gearbox_bearing"] == _list_literal(gearbox, "FEATURES")
    base = _list_literal(generator, "BASE_FEATURES")
    for part in ("generator_bearing_1", "generator_bearing_2"):
        assert F.DOCUMENTED_FEATURES[part] == base + [f"{part}_temp_1h_ago"]


def test_check_deployed_features():
    class Model:
        def __init__(self, features):
            self.features = features

    class Store:
        def __init__(self, mapping):
            self.mapping = mapping

        def get(self, dataset_id, part):
            return self.mapping.get(part)

    good = Store({p: Model(F.DOCUMENTED_FEATURES[p]) for p in PARTS[:2]})
    assert F.check_deployed_features(good, [0]) == {"A-0": {"gearbox_bearing": "match", "generator_bearing_1": "match",
                                                            "generator_bearing_2": "unavailable"}}
    bad = Store({"gearbox_bearing": Model(["wind_speed_avg"])})
    with pytest.raises(ValueError, match="deployed features"):
        F.check_deployed_features(bad, [0], parts=("gearbox_bearing",))


# ---- blocks ------------------------------------------------------------------------------------

def test_block_origins_and_assignment():
    end = pd.Timestamp("2023-08-03 06:00:00")
    origins = F.block_origins(end)
    assert origins[0] == pd.Timestamp("2023-02-03 06:00:00") and origins[-1] == pd.Timestamp("2023-07-03 06:00:00")
    ts = pd.Series([origins[0] - STEP, origins[0], origins[1] - STEP, origins[1], end, end + STEP, pd.NaT])
    assert list(F.assign_blocks(ts, origins, end)) == [0, 1, 1, 2, 6, -1, -1]


# ---- leakage -------------------------------------------------------------------------------------

def test_fit_rows_are_eligible_and_strictly_before_each_origin():
    df = cln_dataset()
    rows, rec, assessed = run_one(df, events(d0=("normal", 0)))
    eligible_ids = set(assessed.loc[assessed["eligible_fit"], "row_id"])
    origins = [pd.Timestamp(o) for o in rec["origins"]]
    gear = [f for f in MeanModel.fits if f["part"] == "gearbox_bearing"]
    assert len(gear) == 6
    for fit, origin in zip(gear, origins):
        ids = fit["y"].astype(int)                      # gearbox target encodes the row id
        assert set(ids) <= eligible_ids
        first_at_origin = int(df.loc[df["timestamp"] >= origin, "row_id"].min())
        assert ids.max() < first_at_origin


def test_locked_quarantined_and_copied_rows_never_reach_fitting_or_residuals():
    d0 = cln_dataset(test_days=10)                       # anomaly; fault at the test start
    d1 = cln_dataset(turbine=1, offset=3.0, seed=1, gear_offset=1e6)   # own targets never collide with copies
    fault_row = int(d0.loc[d0["split"] == "prediction", "row_id"].min())
    locked_pos = fault_row + 5
    quarantined_pos = fault_row - 10 * PER_DAY
    target_positions = {}
    for name, src_pos, dst_pos in (("locked", locked_pos, 150 * PER_DAY), ("quarantined", quarantined_pos, 160 * PER_DAY)):
        for col in ("timestamp",) + V.KEY_SENSOR_COLUMNS:
            d1.loc[dst_pos, col] = d0.loc[src_pos, col]
        target_positions[name] = dst_pos
    d1 = refresh_cln(d1.sort_values(["timestamp", "row_id"], kind="stable").reset_index(drop=True))
    ev = events(d0=("anomaly", fault_row), d1=("normal", 0))
    assessed = V.assess_readings({0: d0, 1: d1}, ev)
    reasons = assessed.set_index(["dataset_id", "row_id"])["exclusion_reason"]
    assert reasons[("A-1", target_positions["locked"])] == "copy_of_locked"
    assert reasons[("A-1", target_positions["quarantined"])] == "copy_of_quarantined"

    for dataset, df in ((0, d0), (1, d1)):
        MeanModel.fits.clear()
        rows, _ = F.run_dataset(dataset, assessed, train_of(df), model_factory=lambda p: MeanModel(p),
                                anomaly_factory=RecordingIF)
        bad = assessed[(assessed["dataset_id"] == f"A-{dataset}") & ~assessed["eligible_fit"]]
        assert not rows["row_id"].isin(bad["row_id"]).any()
        bad_targets = set(df.loc[df["row_id"].isin(bad["row_id"]), "gearbox_bearing_temp"])
        for fit in MeanModel.fits:
            if fit["part"] == "gearbox_bearing":
                assert not bad_targets & set(fit["y"])
    q = assessed[(assessed["dataset_id"] == "A-0") & assessed["is_quarantined"] & (assessed["split"] == "train")]
    assert len(q) > 0


def test_test_rows_are_never_featurised(monkeypatch):
    seen = []
    real = F.make_features

    def spy(readings):
        seen.append(set(readings["split"]))
        return real(readings)

    monkeypatch.setattr(F, "make_features", spy)
    df = cln_dataset()
    run_one(df, events(d0=("normal", 0)))
    assert seen == [{"train"}]
    with pytest.raises(ValueError, match="only accepts training rows"):
        F.build_features(df)


def test_residual_uses_the_model_fitted_for_its_own_block():
    df = cln_dataset()
    rows, rec, assessed = run_one(df, events(d0=("normal", 0)))
    t = train_of(df)
    for b, origin in enumerate([pd.Timestamp(o) for o in rec["origins"]], start=1):
        fit_mean = t.loc[t["timestamp"] < origin, "gearbox_bearing_temp"].mean()
        r = rows[rows["block"] == b]
        expected = r["row_id"].astype(float) - fit_mean
        ok = r["residual_gearbox_bearing"].notna()
        assert ok.any()
        np.testing.assert_allclose(r.loc[ok, "residual_gearbox_bearing"], expected[ok])


# ---- calibration ----------------------------------------------------------------------------------

def test_noise_and_anomaly_use_only_the_two_preceding_blocks():
    df = cln_dataset()
    rows, rec, _ = run_one(df, events(d0=("normal", 0)))
    assert len(RecordingIF.fits) == 5                      # blocks 2..6
    for b in range(2, 7):
        source = rows[rows["block"].isin(range(max(1, b - 2), b))]
        for part in PARTS:
            expected = robust_spread(source[f"residual_{part}"])
            assert rec["calibration"][str(b)]["noise"][part] == pytest.approx(expected)
            got = rows.loc[rows["block"] == b, f"noise_{part}"].dropna().unique()
            assert len(got) == 1 and got[0] == pytest.approx(expected)
        fit_X = RecordingIF.fits[b - 2]
        complete = source[[f"residual_{p}" for p in PARTS]].dropna()
        assert len(fit_X) == len(complete)
        assert list(fit_X.columns) == list(PARTS)
        np.testing.assert_allclose(fit_X.to_numpy(), complete.to_numpy())


def test_block_one_is_calibration_only():
    df = cln_dataset()
    rows, _, _ = run_one(df, events(d0=("normal", 0)))
    b1 = rows[rows["block"] == 1]
    assert (b1["role"] == "calibration_only").all() and (b1["train_month"] == 7).all()
    assert b1[[f"z_{p}" for p in PARTS] + ["anomaly_score"]].isna().all().all()
    assert not b1["threshold_use"].any()
    assert (rows.loc[rows["block"] > 1, "role"] == "evaluation").all()


def test_z_is_residual_divided_by_noise():
    df = cln_dataset()
    rows, _, _ = run_one(df, events(d0=("normal", 0)))
    r = rows[rows["block"] == 4]
    np.testing.assert_allclose(r["z_generator_bearing_1"], r["residual_generator_bearing_1"] / r["noise_generator_bearing_1"])


# ---- missing values (L-07) -------------------------------------------------------------------------

def test_missing_target_or_feature_gives_nan_and_anomaly_needs_all_parts():
    df = cln_dataset()
    origins = F.block_origins(train_of(df)["timestamp"].max())
    pos = int(df.loc[df["timestamp"] >= origins[2] + pd.Timedelta(days=3), "row_id"].min())
    df.loc[pos, "generator_bearing_1_temp"] = np.nan        # missing target (and the lag 6 rows later)
    df.loc[pos + 100, "ambient_temp"] = np.nan              # missing feature for every part
    rows, _, _ = run_one(df, events(d0=("normal", 0)))
    r = rows.set_index("row_id")
    assert np.isnan(r.loc[pos, "residual_generator_bearing_1"])
    assert np.isfinite(r.loc[pos, "residual_generator_bearing_2"])
    assert np.isnan(r.loc[pos + 6, "residual_generator_bearing_1"])   # its own 1h lag is missing
    assert r.loc[pos + 100, [f"residual_{p}" for p in PARTS]].isna().all()
    assert np.isnan(r.loc[pos, "anomaly_score"]) and np.isnan(r.loc[pos + 100, "anomaly_score"])
    assert np.isfinite(r.loc[pos + 50, "anomaly_score"])


# ---- skipped folds, threshold rows and exposure ----------------------------------------------------

def test_fold_with_too_few_fit_rows_is_skipped_and_recorded():
    df = cln_dataset()
    rows, rec, _ = run_one(df, events(d0=("normal", 0)), min_fit_rows=10 ** 9)
    assert all(f["status"] == "skipped_too_few_fit_rows" for f in rec["parts"]["gearbox_bearing"]["folds"])
    assert rows[[f"residual_{p}" for p in PARTS]].isna().all().all()
    assert not rows["threshold_use"].any()


def test_threshold_rows_are_owned_eligible_evaluation_rows():
    d0 = cln_dataset()
    d1 = cln_dataset(offset=2.0, seed=3)
    src = d0.sample(500, random_state=1).index
    for col in ("timestamp",) + V.KEY_SENSOR_COLUMNS:
        d1.loc[src, col] = d0.loc[src, col].to_numpy()       # same turbine, same physical readings
    refresh_cln(d1)
    ev = events(d0=("normal", 0), d1=("normal", 0))
    assessed = V.assess_readings({0: d0, 1: d1}, ev)
    rows1, _ = F.run_dataset(1, assessed, train_of(d1), model_factory=lambda p: MeanModel(p),
                             anomaly_factory=RecordingIF)
    thr = rows1[rows1["threshold_use"]]
    assert thr["eligible_threshold"].all() and (thr["block"] >= 2).all()
    copied = set(d1.loc[src, "row_id"])
    assert not thr["row_id"].isin(copied).any()               # owned by A-0, counted there once
    assert rows1["row_id"].isin(copied).any()                 # but still part of A-1's own residuals


def test_turbine_with_no_eligible_evaluation_rows_is_reported_not_evaluable():
    table = pd.DataFrame({"turbine_id": ["A-T1"] * 3, "threshold_use": [True, True, False]})
    out = F.exposure_summary(table, ["A-T1", "A-T13"])
    assert out["A-T1"]["evaluable"] and out["A-T1"]["threshold_readings"] == 2
    assert out["A-T13"] == {"threshold_readings": 0, "turbine_months": 0.0, "evaluable": False,
                            "note": "not evaluable: 0 healthy exposure in the evaluation window"}


# ---- whole run from files: determinism and record ---------------------------------------------------

def write_project(tmp_path):
    root = tmp_path / "Data"
    (root / "cln").mkdir(parents=True)
    cln_dataset(turbine=1, encode_row_id=False).to_csv(root / "cln" / "0_cln.csv", sep=";", index=False)
    cln_dataset(turbine=2, offset=3.0, seed=4, encode_row_id=False).to_csv(root / "cln" / "5_cln.csv", sep=";", index=False)
    cln_dataset(turbine=3, offset=6.0, seed=5, encode_row_id=False).to_csv(root / "cln" / "7_cln.csv", sep=";", index=False)
    pd.DataFrame({"event_id": [0, 5, 7], "event_label": ["normal", "normal", "anomaly"],
                  "event_start_id": [0, 0, 10 ** 9]}).to_csv(root / "event_info.csv", sep=";", index=False)
    return root


def test_run_folds_is_deterministic_and_records_everything(tmp_path):
    root = write_project(tmp_path)
    kw = dict(root=root, model_factory=lambda p: MeanModel(p), anomaly_factory=RecordingIF)
    table, record = F.run_folds(**kw)
    table2, record2 = F.run_folds(**kw)
    assert record == record2 and record["table_sha256"] == record2["table_sha256"]
    pd.testing.assert_frame_equal(table, table2)
    json.dumps(record, allow_nan=False)                        # serialisable, no NaN
    assert record["validation_split_sha256"] == V.build_validation_split(root=root)[1]["record_sha256"]
    assert set(record["environment"]) >= {"python", "pandas", "numpy", "lightgbm", "scikit-learn"}
    assert record["parameters"]["features"] == F.DOCUMENTED_FEATURES
    # A-7 has an unavailable fault start -> whole dataset excluded -> its turbine is not evaluable
    assert record["exposure"]["A-T3"]["evaluable"] is False
    assert record["not_evaluable_turbines"] == ["A-T3"]
    assert record["exposure"]["A-T1"]["evaluable"] and record["exposure"]["A-T2"]["evaluable"]
    assert table.loc[table["dataset_id"] == "A-7"].empty
    assert record["pooled_exposure_turbine_months"] == pytest.approx(
        sum(e["turbine_months"] for e in record["exposure"].values()))
    assert set(record["diagnostics"]) == set(PARTS)


def test_run_folds_subset_still_uses_the_farm_wide_split(tmp_path):
    root = write_project(tmp_path)
    table, record = F.run_folds(["A-5"], root=root, model_factory=lambda p: MeanModel(p), anomaly_factory=RecordingIF)
    assert set(table["dataset_id"]) == {"A-5"}
    assert [d["dataset_id"] for d in record["datasets"]] == ["A-5"]
    with pytest.raises(ValueError, match="not in the validation split"):
        F.run_folds(["A-99"], root=root, model_factory=lambda p: MeanModel(p))


def test_tied_timestamps_keep_file_order_like_the_deployed_pipeline():
    """Regression: Data/cln stores folded leap-day readings with equal timestamps, larger row_id first.

    The precomputed columns (and features.py main) use a stable timestamp-only sort, so build_features
    must keep that file order; sorting ties by row_id would change wind_jump and the 1-hour lags.
    """
    df = cln_dataset(n_days=30, test_days=0)
    day = df["timestamp"].dt.normalize() == T0 + pd.Timedelta(days=10)
    next_day = df["timestamp"].dt.normalize() == T0 + pd.Timedelta(days=11)
    df.loc[next_day, "timestamp"] = df.loc[next_day, "timestamp"] - pd.Timedelta(days=1)   # fold day 11 onto day 10
    folded = df[day | next_day].sort_values(["timestamp", "row_id"], ascending=[True, False], kind="stable")
    df = pd.concat([df[~(day | next_day)], folded]).sort_values("timestamp", kind="stable").reset_index(drop=True)
    assert df["timestamp"].duplicated().any()
    refresh_cln(df)                                       # precomputed in file order, as Data/cln is
    feats, check = F.build_features(train_of(df))
    assert all(v == 1.0 for v in check.values())
    reordered = make_features(train_of(df).sort_values(["timestamp", "row_id"], kind="stable")).set_index("row_id")
    assert not np.allclose(reordered.loc[feats.index, "wind_jump"], feats["wind_jump"], equal_nan=True)


def test_feature_disagreement_with_precomputed_columns_raises():
    df = cln_dataset()
    df.loc[5000, "temp_1h_ago"] = -999.0
    with pytest.raises(ValueError, match="disagrees with the precomputed 'temp_1h_ago'"):
        F.build_features(train_of(df))


def test_write_outputs(tmp_path):
    pytest.importorskip("pyarrow")
    root = write_project(tmp_path)
    table, record = F.run_folds(root=root, model_factory=lambda p: MeanModel(p), anomaly_factory=RecordingIF)
    paths = F.write_outputs(table, record, tmp_path / "out")
    assert json.loads(paths["record"].read_text(encoding="utf-8")) == record
    assert len(pd.read_parquet(paths["table"])) == len(table)


# ---- real classes (Varun's), only where LightGBM and scikit-learn are installed -----------------------

def test_real_models_smoke():
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    df = cln_dataset(encode_row_id=False)
    assessed = V.assess_readings({0: df}, events(d0=("normal", 0)))
    rows, rec = F.run_dataset(0, assessed, train_of(df))
    assert all(f["status"] == "fitted" for p in PARTS for f in rec["parts"][p]["folds"])
    assert rows["residual_gearbox_bearing"].notna().mean() > 0.9
    scores = rows["anomaly_score"].dropna()
    assert len(scores) and scores.between(0, 1).all()
    assert rec["parts"]["gearbox_bearing"]["folds"][-1]["mae"] < 2.0
