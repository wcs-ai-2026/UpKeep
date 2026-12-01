from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from remap import sensor_names

QUARANTINE_DAYS = 30
DEFAULT_DATASETS = ("0", "10", "25")
TRAIN_SCRIPTS = (
    "train_lgbm_gearbox.py",
    "train_lgbm_gearbox_oil.py",
    "train_lgbm_generator.py",
    "tune_lgbm_settings.py",
)
PROXY_COLUMNS = {"row_id", "id", "timestamp", "time_stamp", "turbine_id", "asset_id", "dataset_id"}
OUTPUT_FAULT_FIELDS = {"fault_event", "days_to_fault"}
STATUS_SPLIT_RAW = {"status_type_id", "train_test"}


def _header(path: Path, sep: str) -> List[str]:
    return list(pd.read_csv(path, sep=sep, nrows=0).columns) if path.is_file() else []


def forbidden_columns(data: Path) -> Set[str]:
    names = set(STATUS_SPLIT_RAW) | {sensor_names[c] for c in STATUS_SPLIT_RAW}
    names |= set(_header(data / "event_info.csv", ";"))
    names |= set(_header(data / "fault_events.csv", ","))
    names |= OUTPUT_FAULT_FIELDS | PROXY_COLUMNS
    return names


def script_feature_lists(path: Path) -> Dict[str, List[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    literals: Dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                literals[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    source = path.read_text(encoding="utf-8")
    lists: Dict[str, List[str]] = {}
    if isinstance(literals.get("FEATURES"), list):
        lists["FEATURES"] = list(literals["FEATURES"])
    elif isinstance(literals.get("BASE_FEATURES"), list):
        if 'f"{target}_1h_ago"' not in source:
            raise ValueError(f"{path.name}: FEATURES is built in a way this check does not understand")
        for target in literals.get("TARGETS", []):
            lists[target] = list(literals["BASE_FEATURES"]) + [f"{target}_1h_ago"]
    else:
        raise ValueError(f"{path.name}: no FEATURES or BASE_FEATURES list literal found")
    targets = literals.get("TARGETS") or ([literals["TARGET"]] if "TARGET" in literals else [])
    lists["_targets"] = list(targets)
    return lists


class Report:
    def __init__(self):
        self.items: List[dict] = []

    def add(self, check: str, result: str, detail: str) -> None:
        self.items.append({"check": check, "result": result, "detail": detail})
        print(f"[{result}] {check}: {detail}")

    @property
    def failed(self) -> bool:
        return any(item["result"] == "FAIL" for item in self.items)


def check_scripts(report: Report, forbidden: Set[str]) -> None:
    for name in TRAIN_SCRIPTS:
        path = ROOT / name
        if not path.is_file():
            report.add(f"script {name}", "SKIP", "file not found")
            continue
        lists = script_feature_lists(path)
        targets = set(lists.pop("_targets"))
        for label, features in lists.items():
            bad = sorted((set(features) & forbidden) | (set(features) & targets))
            if bad:
                report.add(f"script {name} [{label}]", "FAIL", f"uses forbidden input(s) {bad}")
            else:
                report.add(f"script {name} [{label}]", "PASS", ", ".join(features))


def check_parquets(report: Report, data: Path, datasets: Iterable[str], forbidden: Set[str]) -> None:
    for n in datasets:
        path = data / "processed" / f"features_{n}.parquet"
        if not path.is_file():
            report.add(f"features_{n}.parquet", "SKIP", "not built locally")
            continue
        columns = set(pd.read_parquet(path).columns) - {"row_id"}
        bad = sorted(columns & forbidden)
        report.add(f"features_{n}.parquet", "FAIL" if bad else "PASS",
                   f"forbidden column(s) {bad}" if bad else f"{len(columns)} feature columns, none forbidden")


def check_saved_models(report: Report, forbidden: Set[str]) -> None:
    import joblib

    folder = ROOT / "models_saved"
    files = sorted(folder.glob("*.joblib")) if folder.is_dir() else []
    if not files:
        report.add("saved models", "SKIP", "no models_saved/*.joblib here (gitignored); rerun where they exist")
        return
    for path in files:
        data = joblib.load(path)
        features = data.get("features") if isinstance(data, dict) else getattr(data, "features", None)
        if isinstance(data, dict) and "fixed_value" in data and not features:
            report.add(f"model {path.name}", "PASS", "fixed-limit baseline, takes no inputs")
            continue
        if not features:
            report.add(f"model {path.name}", "FAIL", "no stored feature list, cannot be checked")
            continue
        bad = sorted(set(features) & forbidden)
        report.add(f"model {path.name}", "FAIL" if bad else "PASS",
                   f"uses {bad}" if bad else ", ".join(features))


def check_guard(report: Report, forbidden: Set[str]) -> None:
    from upkeep.stream.model_store import FORBIDDEN_FEATURES

    missing = sorted(forbidden - set(FORBIDDEN_FEATURES))
    report.add("ModelStore guard", "FAIL" if missing else "PASS",
               f"does not refuse {missing}" if missing else "refuses every forbidden column")


def _readings(data: Path, n: str) -> pd.DataFrame:
    df = pd.read_csv(data / "cln" / f"{n}_cln.csv", sep=";",
                     usecols=["row_id", "turbine_id", "timestamp", "split", "status_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def fault_window(df: pd.DataFrame, event: pd.Series):
    after = df.loc[df["row_id"] >= int(event["event_start_id"]), "timestamp"]
    if after.empty:
        return None, None
    before_end = df.loc[df["row_id"] <= int(event["event_end_id"]), "timestamp"]
    return after.min(), (before_end.max() if not before_end.empty else df["timestamp"].max())


def check_timing(report: Report, data: Path, datasets: Iterable[str], events: pd.DataFrame,
                 cache: Dict[str, pd.DataFrame]) -> None:
    for n in datasets:
        df = cache.setdefault(n, _readings(data, n))
        train = df[df["split"] == "train"]
        test = df[df["split"] == "prediction"]
        event = events.loc[int(n)]
        train_end = train["timestamp"].max()
        problems = []
        if not test.empty and train_end >= test["timestamp"].min():
            problems.append(f"train ends {train_end} after test starts {test['timestamp'].min()}")
        if event["event_label"] == "anomaly":
            start, _ = fault_window(df, event)
            if start is None:
                problems.append("fault start row not in the data; cannot prove training precedes it")
                margin = ""
            else:
                if train_end >= start - pd.Timedelta(days=QUARANTINE_DAYS):
                    problems.append(f"train ends {train_end}, within {QUARANTINE_DAYS} days of fault start {start}")
                margin = f"; {(start - train_end).days} days before fault start {start}"
        else:
            margin = "; no fault in this dataset"
        detail = "; ".join(problems) or f"train ends {train_end}, test starts {test['timestamp'].min()}{margin}"
        report.add(f"timing dataset {n}", "WARN" if problems else "PASS", detail)


def check_overlap(report: Report, data: Path, datasets: Iterable[str], events: pd.DataFrame,
                  cache: Dict[str, pd.DataFrame]) -> None:
    anomalies = events[events["event_label"] == "anomaly"]
    for n in datasets:
        train = cache.setdefault(n, _readings(data, n))
        train = train[train["split"] == "train"]
        turbine = train["turbine_id"].iloc[0]
        hits = []
        for event_id, event in anomalies.iterrows():
            if str(event_id) == n:
                continue
            path = data / "cln" / f"{event_id}_cln.csv"
            if not path.is_file():
                continue
            other = cache.setdefault(str(event_id), _readings(data, str(event_id)))
            if other["turbine_id"].iloc[0] != turbine:
                continue
            start, end = fault_window(other, event)
            if start is None:
                start, end = other["timestamp"].min() + pd.Timedelta(days=QUARANTINE_DAYS), other["timestamp"].max()
            lo = start - pd.Timedelta(days=QUARANTINE_DAYS)
            inside = train["timestamp"].between(lo, end)
            if inside.any():
                hits.append(f"{int(inside.sum())} rows in A-{event_id}'s fault window ({lo:%Y-%m-%d} to {end:%Y-%m-%d})")
        report.add(f"overlap dataset {n} (turbine {turbine})", "WARN" if hits else "PASS",
                   "; ".join(hits) or "no training row falls in another dataset's fault window on this turbine")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check that no fault date, event or status column feeds any model.")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "Data")
    parser.add_argument("--json", type=Path, help="also write the results here")
    args = parser.parse_args(argv)

    data = args.data_dir
    forbidden = forbidden_columns(data)
    print("Forbidden columns:", ", ".join(sorted(forbidden)))
    events = pd.read_csv(data / "event_info.csv", sep=";", parse_dates=["event_start", "event_end"])
    events = events.set_index("event_id")

    report = Report()
    check_scripts(report, forbidden)
    check_parquets(report, data, args.datasets, forbidden)
    check_saved_models(report, forbidden)
    check_guard(report, forbidden)
    cache: Dict[str, pd.DataFrame] = {}
    check_timing(report, data, args.datasets, events, cache)
    check_overlap(report, data, args.datasets, events, cache)

    if args.json:
        args.json.write_text(json.dumps({"forbidden": sorted(forbidden), "items": report.items}, indent=2) + "\n",
                             encoding="utf-8")
    warned = any(item["result"] == "WARN" for item in report.items)
    print("RESULT:", "FAIL" if report.failed else ("PASS with warnings" if warned else "PASS"))
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
