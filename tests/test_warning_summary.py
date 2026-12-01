from unittest import TestCase

import pandas as pd

from warning_summary import (
    build_summary,
    count_false_reds,
    false_red_table,
    summarize_faults,
    turbine_months,
)


def reading(dataset_id, turbine_id, minutes, health, fault_event=None, days_to_fault=None):
    time = pd.Timestamp("2023-01-01") + pd.Timedelta(minutes=minutes)
    return {
        "dataset_id": dataset_id,
        "turbine_id": turbine_id,
        "timestamp": time.isoformat(),
        "health": health,
        "fault_event": fault_event,
        "days_to_fault": days_to_fault,
    }


def fault_results():
    return pd.DataFrame({
        "dataset_id": ["A-1", "A-2", "A-3", "A-4"],
        "window_days": [7.0, 7.0, 7.0, 7.0],
        "warning_detected": [True, True, False, None],
        "lead_time_hours": [48.0, 72.0, None, None],
    })


class FaultSummaryTest(TestCase):
    def test_counts_warned_and_judged_faults(self):
        result = summarize_faults(fault_results())
        self.assertEqual(result["faults_total"], 4)
        self.assertEqual(result["faults_judged"], 3)
        self.assertEqual(result["faults_warned"], 2)
        self.assertEqual(result["median_days_early"], 2.5)

    def test_reads_text_values_from_a_csv(self):
        table = fault_results().astype({"warning_detected": str})
        self.assertEqual(summarize_faults(table)["faults_warned"], 2)

    def test_no_warnings_gives_no_median(self):
        table = fault_results().iloc[2:]
        result = summarize_faults(table)
        self.assertEqual(result["faults_warned"], 0)
        self.assertIsNone(result["median_days_early"])


class FalseRedTest(TestCase):
    def test_red_readings_close_together_are_one_episode(self):
        readings = [
            reading("A-90", "A-T1", 0, "red"),
            reading("A-90", "A-T1", 60, "red"),
            reading("A-90", "A-T1", 120, "green"),
            reading("A-90", "A-T1", 780, "red"),
            reading("A-90", "A-T1", 790, None),
        ]
        counts = count_false_reds(readings, window_days=7)
        self.assertEqual(counts["A-T1"], {"false_red_episodes": 2, "healthy_readings": 4})

    def test_reds_near_a_fault_are_not_false(self):
        readings = [
            reading("A-5", "A-T2", 0, "red", "A-5", days_to_fault=10),
            reading("A-5", "A-T2", 10, "green", "A-5", days_to_fault=7),
            reading("A-5", "A-T2", 780, "red", "A-5", days_to_fault=3),
            reading("A-5", "A-T2", 1600, "red", "A-5", days_to_fault=-1),
            reading("A-5", "A-T2", 2400, "red", "A-5", days_to_fault=None),
        ]
        counts = count_false_reds(readings, window_days=7)
        self.assertEqual(counts["A-T2"], {"false_red_episodes": 1, "healthy_readings": 1})

    def test_episodes_do_not_join_across_datasets(self):
        readings = [
            reading("A-90", "A-T1", 0, "red"),
            reading("A-91", "A-T1", 10, "red"),
        ]
        counts = count_false_reds(readings, window_days=7)
        self.assertEqual(counts["A-T1"]["false_red_episodes"], 2)

    def test_turbine_months(self):
        one_month_of_readings = 30.44 * 24 * 6
        self.assertAlmostEqual(turbine_months(one_month_of_readings), 1.0)

    def test_rate_table_has_a_total_row_and_handles_no_healthy_time(self):
        counts = {
            "A-T1": {"false_red_episodes": 3, "healthy_readings": 30.44 * 24 * 6},
            "A-T2": {"false_red_episodes": 0, "healthy_readings": 0},
        }
        table = false_red_table(counts).set_index("turbine_id")
        self.assertEqual(table.loc["A-T1", "false_reds_per_turbine_month"], 3.0)
        self.assertTrue(pd.isna(table.loc["A-T2", "false_reds_per_turbine_month"]))
        self.assertEqual(table.loc["all turbines", "false_red_episodes"], 3)
        self.assertEqual(table.loc["all turbines", "false_reds_per_turbine_month"], 3.0)


class BuildSummaryTest(TestCase):
    def test_reports_the_three_headline_numbers(self):
        readings = [reading("A-90", "A-T1", minutes * 10, "green") for minutes in range(100)]
        readings.append(reading("A-90", "A-T1", 1000, "red"))
        summary, turbines = build_summary(fault_results(), readings)
        values = summary.set_index("metric")["value"]
        self.assertEqual(values["faults_warned"], 2)
        self.assertEqual(values["median_days_early"], 2.5)
        self.assertGreater(values["false_reds_per_turbine_month"], 0)
        self.assertEqual(values["warning_window_days"], 7.0)
        self.assertEqual(list(turbines["turbine_id"]), ["A-T1", "all turbines"])

    def test_mixed_warning_windows_are_rejected(self):
        table = fault_results()
        table.loc[0, "window_days"] = 3.0
        with self.assertRaises(ValueError):
            build_summary(table, [])
