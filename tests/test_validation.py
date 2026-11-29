"""Tests for upkeep.health.validation (SCRUM-46 Phase 1). Synthetic data only; no models."""
import json

import numpy as np
import pandas as pd
import pytest

from upkeep.health import validation as v
from upkeep.health.validation import (
    KEY_COMPLETE, KEY_PARTIAL, KEY_SENSOR_COLUMNS, KEY_UNKEYABLE, MASK_COLUMNS, PHYSICAL_KEY_FIELDS,
    assess_readings, build_validation_split, duplicate_groups, physical_keys, split_record,
    write_split_record,
)
from upkeep.paths import PROJECT_ROOT, data_dir

T0 = pd.Timestamp("2023-01-01 00:00:00")
STEP = pd.Timedelta(minutes=10)


def make_dataset(n_rows, turbine=1, test_rows=0, offset=0.0, start=T0, row_start=0):
    """One dataset: readings every 10 min, unique values per row, last ``test_rows`` locked."""
    i = np.arange(n_rows)
    df = pd.DataFrame({
        "timestamp": [str(start + k * STEP) for k in i],
        "turbine_id": turbine,
        "row_id": row_start + i,
        "split": ["train"] * (n_rows - test_rows) + ["prediction"] * test_rows,
        "status_id": 0,
        "generator_bearing_1_temp": 40.0 + offset + i * 0.01,
        "generator_bearing_2_temp": 41.0 + offset + i * 0.01,
        "gearbox_bearing_temp": 50.0 + offset + i * 0.01,
        "ambient_temp": 10.0 + offset,
        "wind_speed_avg": 5.0 + offset + i * 0.001,
        "extra_column": 1.0,
    })
    return df


def events(**specs):
    """``events(d0=("anomaly", 30), d1=("normal", 0))`` -> load_events-shaped frame."""
    rows = [{"event_id": int(k[1:]), "event_label": label, "event_start_id": start}
            for k, (label, start) in specs.items()]
    return pd.DataFrame(rows).set_index("event_id")


def copy_row(src, src_pos, dst, dst_pos):
    """Copy one reading's timestamp and key sensor values from ``src`` into ``dst``."""
    for col in ("timestamp",) + KEY_SENSOR_COLUMNS:
        dst.loc[dst.index[dst_pos], col] = src.loc[src.index[src_pos], col]


def row(a, dataset, row_id):
    return a[(a.dataset_id == f"A-{dataset}") & (a.row_id == row_id)].iloc[0]


def assert_never_eligible(r):
    assert r["exclusion_reason"] is not None
    for mask in ("eligible_fit", "eligible_calibration", "eligible_threshold", "healthy_eligible"):
        assert not r[mask]


# ---- key definition -------------------------------------------------------------------------

def test_key_fields_are_the_approved_ones_mapped_to_repository_columns():
    assert PHYSICAL_KEY_FIELDS == {
        "timestamp": "timestamp",
        "generator bearing 1 temperature": "generator_bearing_1_temp",
        "generator bearing 2 temperature": "generator_bearing_2_temp",
        "gearbox bearing temperature": "gearbox_bearing_temp",
        "ambient temperature": "ambient_temp",
        "wind speed": "wind_speed_avg",
    }
    assert v.KEY_DECIMALS == 3


def test_key_columns_exist_in_the_real_cleaned_data():
    path = data_dir(PROJECT_ROOT) / "cln" / "0_cln.csv"
    if not path.is_file():
        pytest.skip("cleaned data not available")
    header = set(pd.read_csv(path, sep=";", nrows=0).columns)
    assert set(v.REQUIRED_COLUMNS) <= header


def test_key_rounds_sensor_values_to_three_decimals():
    df = make_dataset(3)
    df.loc[1, "gearbox_bearing_temp"] = df.loc[0, "gearbox_bearing_temp"] + 0.0004
    df.loc[1, ["timestamp"] + [c for c in KEY_SENSOR_COLUMNS if c != "gearbox_bearing_temp"]] = \
        df.loc[0, ["timestamp"] + [c for c in KEY_SENSOR_COLUMNS if c != "gearbox_bearing_temp"]].values
    df.loc[2] = df.loc[0]
    df.loc[2, "gearbox_bearing_temp"] = df.loc[0, "gearbox_bearing_temp"] + 0.0006
    keys = physical_keys(df)["physical_key"]
    assert keys[0] == keys[1]          # differs only beyond the 3rd decimal
    assert keys[0] != keys[2]          # rounds to a different 3rd decimal


def test_timestamp_representation_does_not_change_the_key():
    a = make_dataset(1)
    b = a.copy()
    b["timestamp"] = pd.to_datetime(b["timestamp"])
    assert physical_keys(a)["physical_key"][0] == physical_keys(b)["physical_key"][0]


def test_matching_timestamp_alone_is_not_a_duplicate():
    d0, d1 = make_dataset(10), make_dataset(10, offset=3.0)   # same timestamps, other values
    a = assess_readings({0: d0, 1: d1}, events(d0=("normal", 0), d1=("normal", 0)))
    assert duplicate_groups(a).empty
    assert a["eligible_threshold"].sum() == 20


# ---- missing values -------------------------------------------------------------------------

def test_missing_sensor_is_an_explicit_token_and_other_fields_still_count():
    df = make_dataset(2)
    df.loc[0, "generator_bearing_1_temp"] = np.nan
    df.loc[1, "wind_speed_avg"] = np.inf
    k = physical_keys(df)
    assert list(k["key_status"]) == [KEY_PARTIAL, KEY_PARTIAL]
    assert k["physical_key"][0].split("|")[1] == v.MISSING_TOKEN
    assert k["physical_key"][1].split("|")[5] == v.MISSING_TOKEN
    assert list(k["key_missing_sensors"]) == [1, 1]


def test_unrelated_readings_with_missing_values_are_not_merged():
    d0, d1 = make_dataset(5), make_dataset(5, offset=2.0)
    d0.loc[2, "generator_bearing_1_temp"] = np.nan
    d1.loc[2, "generator_bearing_1_temp"] = np.nan
    d1.loc[2, "generator_bearing_2_temp"] = np.nan
    a = assess_readings({0: d0, 1: d1}, events(d0=("normal", 0), d1=("normal", 0)))
    assert a["physical_key"].is_unique
    assert duplicate_groups(a, by=()).empty


def test_same_missing_pattern_and_values_is_a_duplicate():
    d0, d1 = make_dataset(5), make_dataset(5, offset=2.0)
    d0.loc[2, "generator_bearing_1_temp"] = np.nan
    copy_row(d0, 2, d1, 4)
    a = assess_readings({0: d0, 1: d1}, events(d0=("normal", 0), d1=("normal", 0)))
    assert len(duplicate_groups(a)) == 2


def test_unkeyable_rows_are_never_eligible():
    df = make_dataset(4)
    df.loc[0, list(KEY_SENSOR_COLUMNS)] = np.nan
    df.loc[1, "timestamp"] = None
    a = assess_readings({0: df}, events(d0=("normal", 0)))
    assert list(a["key_status"][:2]) == [KEY_UNKEYABLE, KEY_UNKEYABLE]
    assert a["physical_key"][:2].isna().all()
    for i in (0, 1):
        assert a.loc[i, "exclusion_reason"] == "unkeyable"
        assert_never_eligible(a.loc[i])
    assert a["key_status"][2] == KEY_COMPLETE and a.loc[2, "eligible_threshold"]


def test_partial_locked_reading_blocks_its_complete_copy():
    d0 = make_dataset(10, test_rows=3)
    d1 = make_dataset(10, offset=5.0)
    copy_row(d0, 8, d1, 1)                        # complete copy of a locked reading ...
    d0.loc[8, "generator_bearing_2_temp"] = np.nan  # ... whose locked original is missing a value
    a = assess_readings({0: d0, 1: d1}, events(d0=("normal", 0), d1=("normal", 0)))
    r = row(a, 1, 1)
    assert r["is_copy_of_locked"] and r["exclusion_reason"] == "copy_of_locked"
    assert_never_eligible(r)


def test_partial_copy_of_a_complete_locked_reading_is_blocked():
    d0 = make_dataset(10, test_rows=3)
    d1 = make_dataset(10, offset=5.0)
    copy_row(d0, 8, d1, 1)
    d1.loc[1, "ambient_temp"] = np.nan
    a = assess_readings({0: d0, 1: d1}, events(d0=("normal", 0), d1=("normal", 0)))
    assert_never_eligible(row(a, 1, 1))


# ---- cross-dataset duplicates and once-per-turbine ownership -----------------------------------

def test_cross_dataset_duplicate_counts_once_per_turbine():
    d0, d1 = make_dataset(10), make_dataset(10, offset=5.0)
    copy_row(d0, 3, d1, 7)
    a = assess_readings({1: d1, 0: d0}, events(d0=("normal", 0), d1=("normal", 0)))
    groups = duplicate_groups(a)
    assert list(groups["dataset_id"]) == ["A-0", "A-1"]
    r0, r1 = row(a, 0, 3), row(a, 1, 7)
    assert r0["eligible_fit"] and r1["eligible_fit"]               # each dataset fits its own models
    assert r0["eligible_threshold"] and not r1["eligible_threshold"]  # counted once (lowest dataset)
    assert not r1["is_turbine_owner"]


def test_same_key_on_different_turbines_is_owned_per_turbine():
    d0, d1 = make_dataset(10, turbine=1), make_dataset(10, turbine=2, offset=5.0)
    copy_row(d0, 3, d1, 7)
    a = assess_readings({0: d0, 1: d1}, events(d0=("normal", 0), d1=("normal", 0)))
    assert row(a, 0, 3)["eligible_threshold"] and row(a, 1, 7)["eligible_threshold"]


# ---- locked test rows ------------------------------------------------------------------------

def test_locked_test_rows_are_never_eligible():
    df = make_dataset(20, test_rows=5)
    a = assess_readings({0: df}, events(d0=("normal", 0)))
    locked = a[a["split"] == "prediction"]
    assert len(locked) == 5 and locked["locked_test"].all()
    assert (locked["exclusion_reason"] == "locked_test").all()
    assert not locked[["eligible_fit", "eligible_calibration", "eligible_threshold"]].any().any()
    assert not a.loc[a["split"] == "train", "locked_test"].any()


@pytest.mark.parametrize("turbine", [1, 2])
def test_locked_reading_cannot_reenter_through_a_duplicate(turbine):
    d0 = make_dataset(10, test_rows=3)
    d1 = make_dataset(10, turbine=turbine, offset=5.0)
    copy_row(d0, 8, d1, 2)
    a = assess_readings({0: d0, 1: d1}, events(d0=("normal", 0), d1=("normal", 0)))
    r = row(a, 1, 2)
    assert r["split"] == "train" and r["is_copy_of_locked"]
    assert r["exclusion_reason"] == "copy_of_locked"
    assert_never_eligible(r)
    assert a["healthy_eligible"].sum() == 7 + 9


# ---- quarantine ------------------------------------------------------------------------------

def quarantine_case():
    """Anomaly dataset: 6000 readings (~41.7 days), fault start at row 5000."""
    df = make_dataset(6000, test_rows=500)
    return df, events(d0=("anomaly", 5000))


def test_quarantine_boundary_is_inclusive_at_fault_start_minus_30_days():
    df, ev = quarantine_case()
    a = assess_readings({0: df}, ev)
    fault = T0 + 5000 * STEP
    boundary = fault - pd.Timedelta(days=30)
    at = a[a["timestamp"] == boundary].iloc[0]
    before = a[a["timestamp"] == boundary - STEP].iloc[0]
    assert at["is_quarantined"] and at["exclusion_reason"] == "pre_fault_quarantine"
    assert_never_eligible(at)
    assert not before["is_quarantined"] and before["eligible_threshold"]
    assert a.loc[a["timestamp"] >= boundary, "is_quarantined"].all()
    assert not a.loc[a["timestamp"] < boundary, "is_quarantined"].any()
    rec = split_record(a)["datasets"][0]
    assert rec["fault_start"] == fault.strftime("%Y-%m-%dT%H:%M:%S")
    assert rec["fault_start_basis"] == v.BASIS_DATA


def test_fault_start_uses_event_start_row_id_and_next_reading_if_removed():
    df, _ = quarantine_case()
    df = df[df["row_id"] != 5000]                     # fault-start reading removed in cleaning
    a = assess_readings({0: df}, events(d0=("anomaly", 5000)))
    assert pd.Timestamp(a["fault_start"].iloc[0]) == T0 + 5001 * STEP


def test_normal_dataset_is_not_quarantined():
    df, _ = quarantine_case()
    a = assess_readings({0: df}, events(d0=("normal", 5000)))
    assert not a["is_quarantined"].any()
    assert a["fault_start"].isna().all()


def test_quarantined_reading_cannot_reenter_through_a_duplicate():
    df, _ = quarantine_case()
    other = make_dataset(100, offset=7.0)
    pos = 4000                                         # inside the quarantine, train split
    copy_row(df, pos, other, 10)
    a = assess_readings({0: df, 1: other}, events(d0=("anomaly", 5000), d1=("normal", 0)))
    assert row(a, 0, pos)["is_quarantined"]
    r = row(a, 1, 10)
    assert r["is_copy_of_quarantined"] and r["exclusion_reason"] == "copy_of_quarantined"
    assert_never_eligible(r)


def unavailable_case():
    """A-0: anomaly with no reading at or after event_start_id. A-1: normal, holds one copy of an A-0 reading."""
    d0 = make_dataset(300)
    d1 = make_dataset(50, offset=7.0)
    copy_row(d0, 10, d1, 4)
    return {0: d0, 1: d1}, events(d0=("anomaly", 9999), d1=("normal", 0))


def test_unavailable_fault_start_excludes_the_whole_dataset_by_default():
    frames, ev = unavailable_case()
    a = assess_readings(frames, ev)                    # default policy: quarantine_dataset
    d0 = a[a["dataset_id"] == "A-0"]
    assert d0["is_fault_start_unavailable"].all() and d0["is_quarantined"].all()
    assert (d0["exclusion_reason"] == "fault_start_unavailable").all()
    assert not d0[["eligible_fit", "eligible_calibration", "eligible_threshold"]].any().any()
    assert d0["fault_start"].isna().all() and d0["quarantine_start"].isna().all()   # nothing inferred


def test_copies_of_an_unavailable_fault_dataset_are_excluded_elsewhere():
    frames, ev = unavailable_case()
    a = assess_readings(frames, ev)
    r = row(a, 1, 4)
    assert r["is_copy_of_quarantined"] and r["is_copy_of_fault_start_unavailable"]
    assert r["exclusion_reason"] == "copy_of_quarantined"
    assert_never_eligible(r)
    assert a.loc[a["dataset_id"] == "A-1", "healthy_eligible"].sum() == 49


def test_record_reports_the_unavailable_fault_exclusion():
    frames, ev = unavailable_case()
    rec = split_record(assess_readings(frames, ev))
    entry = rec["datasets"][0]
    assert entry["fault_start_basis"] == "fault_start_unavailable"
    assert entry["fault_start"] is None and entry["quarantine_start"] is None
    assert entry["dataset_excluded"] == {"reason": "fault_start_unavailable", "rows_excluded": 300,
                                         "rows_in_dataset": 300}
    assert entry["exclusion_reasons"] == {"fault_start_unavailable": 300}
    assert "dataset_excluded" not in rec["datasets"][1]
    assert rec["excluded_datasets"] == {
        "reason": "fault_start_unavailable", "datasets": ["A-0"], "rows_excluded": 300,
        "copies_excluded_in_other_datasets": 1, "copies_by_dataset": {"A-1": 1},
    }
    assert rec["parameters"]["unknown_fault_start"] == "quarantine_dataset"


def test_unavailable_fault_start_error_policy_raises():
    frames, ev = unavailable_case()
    with pytest.raises(ValueError, match="fault start is unknown"):
        assess_readings(frames, ev, unknown_fault_start="error")


def test_fault_start_is_never_inferred_from_the_last_reading():
    frames, ev = unavailable_case()
    with pytest.raises(ValueError, match="unknown_fault_start must be one of"):
        assess_readings(frames, ev, unknown_fault_start="last_reading_bound")
    assert "last_reading_bound" not in v.UNKNOWN_FAULT_START_POLICIES


def test_known_fault_start_is_unaffected_by_the_unavailable_policy():
    df, ev = quarantine_case()
    a = assess_readings({0: df}, ev)
    assert not a["is_fault_start_unavailable"].any()
    assert split_record(a)["excluded_datasets"]["datasets"] == []


# ---- other exclusions and input checks ---------------------------------------------------------

def test_status_not_normal_and_unknown_split_are_excluded():
    df = make_dataset(5)
    df.loc[0, "status_id"] = 3
    df.loc[1, "split"] = "validation"
    a = assess_readings({0: df}, events(d0=("normal", 0)))
    assert a.loc[0, "exclusion_reason"] == "status_not_normal"
    assert a.loc[1, "exclusion_reason"] == "unknown_split"
    assert a["healthy_eligible"].sum() == 3


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.drop(columns=["wind_speed_avg"]), "missing required"),
    (lambda d: d.assign(row_id=0), "duplicate row_id"),
    (lambda d: d.assign(turbine_id=np.arange(len(d))), "exactly one turbine"),
])
def test_bad_input_is_rejected(mutate, match):
    with pytest.raises(ValueError, match=match):
        assess_readings({0: mutate(make_dataset(5))}, events(d0=("normal", 0)))


def test_dataset_given_twice_is_rejected():
    with pytest.raises(ValueError, match="only once"):
        assess_readings({0: make_dataset(3), "A-0": make_dataset(3)}, events(d0=("normal", 0)))


def test_dataset_missing_from_events_is_a_configuration_error():
    with pytest.raises(KeyError):
        assess_readings({5: make_dataset(3)}, events(d0=("normal", 0)))


# ---- identity, accounting, determinism and the leakage invariant ---------------------------------

def test_original_index_and_dataset_identity_are_preserved():
    df = make_dataset(4)
    df.index = [100, 7, 55, 3]
    a = assess_readings({"A-12": df}, events(d12=("normal", 0)))
    assert list(a["source_index"]) == [100, 7, 55, 3]
    assert list(a["row_id"]) == [0, 1, 2, 3]
    assert set(a["dataset_id"]) == {"A-12"} and set(a["turbine_id"]) == {"A-T1"}


def random_farm(seed=0):
    """Three datasets on two turbines with many cross-copies, missing values and a fault."""
    rng = np.random.default_rng(seed)
    d0 = make_dataset(6000, turbine=1, test_rows=400)
    d1 = make_dataset(3000, turbine=1, test_rows=200, offset=3.0)
    d2 = make_dataset(3000, turbine=2, test_rows=200, offset=6.0)
    frames = {0: d0, 1: d1, 2: d2}
    for _ in range(300):
        src, dst = rng.choice(3, size=2, replace=False)
        copy_row(frames[src], rng.integers(len(frames[src])), frames[dst], rng.integers(len(frames[dst])))
    for d in frames.values():
        idx = rng.choice(len(d), size=20, replace=False)
        cols = rng.choice(list(KEY_SENSOR_COLUMNS), size=20)
        for i, c in zip(idx, cols):
            d.loc[d.index[i], c] = np.nan
    return frames, events(d0=("anomaly", 5000), d1=("normal", 0), d2=("normal", 0))


def test_every_row_has_exactly_one_outcome_and_counts_add_up():
    frames, ev = random_farm()
    a = assess_readings(frames, ev)
    assert len(a) == sum(len(d) for d in frames.values())
    eligible = a["exclusion_reason"].isna()
    assert (eligible == a["healthy_eligible"]).all()
    rec = split_record(a)
    assert sum(rec["totals"]["exclusion_reasons"].values()) == len(a)
    for entry, (n, d) in zip(rec["datasets"], sorted(frames.items())):
        assert entry["rows"] == len(d)
        assert sum(entry["exclusion_reasons"].values()) == len(d)
        assert entry["exclusion_reasons"].get("eligible", 0) == entry["healthy_eligible"]
        assert entry["masks"]["eligible_threshold"] + entry["non_owner_duplicates"] == entry["healthy_eligible"]
        assert entry["masks"]["locked_test"] == entry["rows_by_split"].get("prediction", 0)
    assert rec["totals"]["masks"]["eligible_threshold"] <= rec["totals"]["masks"]["eligible_fit"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_locked_or_quarantined_reading_reaches_any_eligible_set(seed):
    frames, ev = random_farm(seed)
    a = assess_readings(frames, ev)
    protected = a["is_locked"] | a["is_quarantined"]
    protected_keys = set(a.loc[protected & a["physical_key"].notna(), "physical_key"])
    for mask in ("eligible_fit", "eligible_calibration", "eligible_threshold"):
        chosen = a[a[mask]]
        assert not chosen["is_locked"].any() and not chosen["is_quarantined"].any()
        assert not chosen["physical_key"].isin(protected_keys).any()
        assert chosen["physical_key"].notna().all()
    # once per turbine
    thr = a[a["eligible_threshold"]]
    assert not thr.duplicated(["turbine_id", "physical_key"]).any()


def test_output_is_deterministic_and_independent_of_input_order():
    frames, ev = random_farm()
    first = split_record(assess_readings(frames, ev))
    second = split_record(assess_readings(frames, ev))
    reordered = {k: frames[k] for k in (2, 0, 1)}
    third = split_record(assess_readings(reordered, ev))
    assert first == second == third
    assert first["record_sha256"] == third["record_sha256"]
    assert len(first["record_sha256"]) == 64


def test_record_changes_when_an_exclusion_changes():
    frames, ev = random_farm()
    base = split_record(assess_readings(frames, ev))
    shorter = split_record(assess_readings(frames, ev, quarantine_days=14))
    assert base["record_sha256"] != shorter["record_sha256"]
    assert shorter["totals"]["flags"]["is_quarantined"] < base["totals"]["flags"]["is_quarantined"]


# ---- files ------------------------------------------------------------------------------------

def write_project(tmp_path):
    root = tmp_path / "Data"
    (root / "cln").mkdir(parents=True)
    d0 = make_dataset(6000, test_rows=500)
    d3 = make_dataset(200, offset=4.0)
    copy_row(d0, 5800, d3, 5)                      # copy of a locked reading
    d0.to_csv(root / "cln" / "0_cln.csv", sep=";", index=False)
    d3.to_csv(root / "cln" / "3_cln.csv", sep=";", index=False)
    pd.DataFrame({"event_id": [0, 3], "event_label": ["anomaly", "normal"],
                  "event_start_id": [5000, 0]}).to_csv(root / "event_info.csv", sep=";", index=False)
    return root


def test_build_from_files_and_write_record(tmp_path):
    root = write_project(tmp_path)
    assessed, record = build_validation_split(root=root)
    assert [d["dataset_id"] for d in record["datasets"]] == ["A-0", "A-3"]
    assert all(len(d["source_file_sha256"]) == 64 for d in record["datasets"])
    assert row(assessed, 3, 5)["exclusion_reason"] == "copy_of_locked"
    path = write_split_record(record, tmp_path / "out" / "split.json")
    assert json.loads(path.read_text(encoding="utf-8")) == record
    _, again = build_validation_split(root=root)
    assert again["record_sha256"] == record["record_sha256"]


def test_cli_writes_record(tmp_path, capsys):
    root = write_project(tmp_path)
    out = tmp_path / "split.json"
    assert v.main(["--data-dir", str(root), "--output", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["record_sha256"] == json.loads(out.read_text(encoding="utf-8"))["record_sha256"]
