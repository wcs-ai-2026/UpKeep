"""SCRUM-35 generator lag features added to seed (replay) and cleaned (noise) readings.

The lags come from Satujan's make_features (used as-is); these tests check that
missing lags are added, present columns are untouched, gaps stay NaN, and that
on the real data the result equals Data/processed/features_<n>.parquet.
"""
import numpy as np
import pandas as pd
import pytest

import upkeep.generator_lags as gl
from upkeep.generator_lags import GENERATOR_LAGS, add_generator_lags
from upkeep.health import noise
from upkeep.models.lgbm_nbm import LightGBMNormalModel
from upkeep.parts import PART_SENSORS
from upkeep.paths import data_dir

LAG1, LAG2 = GENERATOR_LAGS
GEN1, GEN2 = PART_SENSORS["generator_bearing_1"], PART_SENSORS["generator_bearing_2"]


def readings(n=60, seed=0):
    """10-minute readings with every column make_features reads."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2023-01-01", periods=n, freq="10min")
    df = pd.DataFrame({
        "row_id": np.arange(100, 100 + n), "timestamp": ts,
        "wind_speed_avg": rng.uniform(3, 12, n), "wind_speed_max": rng.uniform(12, 18, n),
        "wind_speed_std": rng.uniform(0.1, 2, n), "grid_power_avg": rng.uniform(0, 2000, n),
        "ambient_temp": rng.normal(10, 3, n),
    })
    for sensor in PART_SENSORS.values():
        df[sensor] = rng.normal(50, 5, n)
    return df


def test_missing_lags_equal_the_reading_one_hour_earlier():
    df = readings()
    out = add_generator_lags(df)
    for lag, sensor in ((LAG1, GEN1), (LAG2, GEN2)):
        assert out[lag].iloc[:6].isna().all()  # no reading 1 h earlier -> NaN, never filled
        np.testing.assert_allclose(out[lag].iloc[6:].to_numpy(), df[sensor].iloc[:-6].to_numpy())
    assert list(out.columns) == list(df.columns) + [LAG1, LAG2]
    pd.testing.assert_frame_equal(out[df.columns], df)  # nothing else changed


def test_gap_in_time_gives_nan_not_a_stale_value():
    """make_features looks exactly 6 rows back and keeps it only if that is 1 h earlier.

    So a lag is either NaN or exactly the reading 1 h earlier; with no reading
    1 h earlier it is always NaN. (Just after a gap it can be NaN even though a
    reading 1 h earlier exists: conservative, and the same as in training.)
    """
    df = readings().drop(index=[20, 21, 22]).reset_index(drop=True)  # 30-minute hole
    out = add_generator_lags(df)
    ts = out["timestamp"]
    n_values = 0
    for i in range(len(out)):
        earlier = df.loc[ts == ts.iloc[i] - pd.Timedelta(hours=1), GEN1]
        value = out[LAG1].iloc[i]
        if earlier.empty:
            assert np.isnan(value)
        elif not np.isnan(value):
            assert value == pytest.approx(earlier.iloc[0])
            n_values += 1
    assert n_values > 30  # still filled wherever the row 6 back is exactly 1 h earlier


def test_unsorted_input_keeps_its_order_and_index():
    df = readings()
    shuffled = df.sample(frac=1, random_state=1)
    out = add_generator_lags(shuffled)
    assert out.index.equals(shuffled.index)
    assert out["row_id"].tolist() == shuffled["row_id"].tolist()
    expected = add_generator_lags(df).set_index("row_id")[LAG1]
    np.testing.assert_allclose(out.set_index("row_id")[LAG1].loc[expected.index], expected, equal_nan=True)


def test_present_columns_are_never_overwritten():
    df = readings()
    df[LAG1] = -1.0
    out = add_generator_lags(df)
    assert (out[LAG1] == -1.0).all()
    assert out[LAG2].iloc[6:].notna().all()  # only the missing one was added


def test_not_needed_means_no_change_and_no_make_features_call(monkeypatch):
    def boom(_):
        raise AssertionError("make_features should not be called")
    monkeypatch.setattr(gl, "make_features", boom)
    df = readings()[["row_id", "timestamp", GEN1]]
    assert add_generator_lags(df, needed=["x1", "x2"]) is df


def test_needed_adds_only_that_lag():
    out = add_generator_lags(readings(), needed=[LAG2, "x1"])
    assert LAG2 in out.columns and LAG1 not in out.columns


@pytest.mark.parametrize("drop", ["row_id", "timestamp"])
def test_missing_identity_columns_raise_a_clear_error(drop):
    with pytest.raises(ValueError, match="cannot build"):
        add_generator_lags(readings().drop(columns=drop))


@pytest.mark.parametrize("drop", ["wind_speed_avg", "wind_speed_max", "wind_speed_std", "grid_power_avg",
                                  "ambient_temp", "gearbox_bearing_temp"])
def test_missing_unrelated_input_column_still_gives_the_same_lags(drop):
    """SCRUM-49: a sensor column the lags don't use being absent must not stop replay."""
    df = readings()
    expected = add_generator_lags(df)[[LAG1, LAG2]]
    out = add_generator_lags(df.drop(columns=drop))
    pd.testing.assert_frame_equal(out[[LAG1, LAG2]], expected)
    assert drop not in out.columns  # the NaN stand-in is not added to the caller's data


def test_duplicate_row_ids_are_refused():
    df = readings()
    df.loc[5, "row_id"] = df.loc[4, "row_id"]
    with pytest.raises(ValueError, match="duplicate row_id"):
        add_generator_lags(df)


# ---- noise calibration with a model that needs a lag missing from Data/cln -------

def test_noise_calibration_adds_the_lag_a_model_needs(tmp_path):
    data_root, models_root = tmp_path / "Data", tmp_path / "models_saved"
    (data_root / "cln").mkdir(parents=True)
    rng = np.random.default_rng(3)
    n_train, n_test = 120 * 144, 144
    df = readings(n_train + n_test, seed=3)
    df[GEN1] = 40 + np.cumsum(rng.normal(scale=0.2, size=len(df)))  # slow-moving, so the lag is informative
    df["split"] = ["train"] * n_train + ["prediction"] * n_test
    df["status_id"] = 0
    df.to_csv(data_root / "cln" / "7_cln.csv", sep=";", index=False)  # no lag column, like Data/cln
    assert LAG1 not in pd.read_csv(data_root / "cln" / "7_cln.csv", sep=";", nrows=1).columns

    train = add_generator_lags(df[df.split == "train"])
    model = LightGBMNormalModel()  # deployed type; handles the NaN lags of the first hour
    model.fit(train[["wind_speed_avg", LAG1]], train[GEN1])
    model.save(models_root / f"lgbm_{GEN1}_7.joblib")

    levels, meta = noise.compute_noise_levels(7, "lgbm", models_root, data_root,
                                              parts=("generator_bearing_1",))
    assert levels["generator_bearing_1"] is not None and levels["generator_bearing_1"] > 0
    assert meta["parts"]["generator_bearing_1"]["features"] == ["wind_speed_avg", LAG1]


# ---- real data: equals Satujan's saved feature files -------------------------------

DATASETS = (0, 10, 25)


def _processed(n):
    path = data_dir() / "processed" / f"features_{n}.parquet"
    if not path.is_file():
        pytest.skip(f"{path} not present")
    return pd.read_parquet(path).set_index("row_id")


@pytest.mark.parametrize("n", DATASETS)
def test_replay_seed_lags_equal_processed_features(n):
    from upkeep.stream.replay import load_dataset
    if not (data_dir() / "seed" / f"{n}.parquet").is_file():
        pytest.skip("seed data not present")
    proc = _processed(n)
    df = load_dataset(n).set_index("row_id")
    assert set(df.index) == set(proc.index)
    for lag in GENERATOR_LAGS:
        np.testing.assert_allclose(df.loc[proc.index, lag], proc[lag], equal_nan=True)


@pytest.mark.parametrize("n", DATASETS)
def test_cleaned_lags_equal_processed_features(n):
    if not noise.cln_path(n).is_file():
        pytest.skip("cleaned data not present")
    proc = _processed(n)
    df = add_generator_lags(noise.load_cleaned(n)).set_index("row_id")
    assert set(df.index) == set(proc.index)
    for lag in GENERATOR_LAGS:
        np.testing.assert_allclose(df.loc[proc.index, lag], proc[lag], equal_nan=True)
