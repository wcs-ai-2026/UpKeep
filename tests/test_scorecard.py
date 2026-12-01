"""Tests for the SCRUM-67 scorecard helpers and the full eval's small steps."""
import math
import unittest

import pandas as pd

import full_eval
from upkeep.scorecard import (
    FAULT, HEALTHY, WARNING_WINDOW, colour_mix, error_stats, is_in_scope,
    label_periods, markdown_table, reading_period, roc_auc,
)


class LabelPeriodsTest(unittest.TestCase):
    def test_no_fault_means_all_healthy(self):
        times = pd.Series(pd.date_range("2023-01-01", periods=3, freq="D"))
        self.assertEqual(list(label_periods(times, None, pd.Timedelta(days=7))), [HEALTHY] * 3)

    def test_healthy_window_and_fault(self):
        times = pd.Series(pd.to_datetime(["2023-01-01", "2023-01-09", "2023-01-10", "2023-01-11"]))
        start = pd.Timestamp("2023-01-10")
        labels = label_periods(times, start, pd.Timedelta(days=7))
        self.assertEqual(list(labels), [HEALTHY, WARNING_WINDOW, FAULT, FAULT])


class ErrorStatsTest(unittest.TestCase):
    def test_numbers(self):
        stats = error_stats([1.0, -1.0, 2.0])
        self.assertEqual(stats["readings"], 3)
        self.assertAlmostEqual(stats["mae_c"], 4 / 3)
        self.assertAlmostEqual(stats["rmse_c"], math.sqrt(2))
        self.assertAlmostEqual(stats["bias_c"], 2 / 3)

    def test_missing_values_are_ignored(self):
        self.assertEqual(error_stats([None, 2.0])["readings"], 1)

    def test_empty(self):
        self.assertEqual(error_stats([]), {"readings": 0, "mae_c": None, "rmse_c": None, "bias_c": None})


class RocAucTest(unittest.TestCase):
    def test_perfect_and_reversed(self):
        self.assertEqual(roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertEqual(roc_auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0)

    def test_ties_count_half(self):
        self.assertEqual(roc_auc([1, 0], [0.5, 0.5]), 0.5)

    def test_one_group_only(self):
        self.assertIsNone(roc_auc([0, 0], [0.1, 0.2]))


class ColourMixTest(unittest.TestCase):
    def test_reading_period(self):
        self.assertEqual(reading_period({"fault_event": None}, 7), HEALTHY)
        self.assertEqual(reading_period({"fault_event": "A-0", "days_to_fault": 9}, 7), HEALTHY)
        self.assertEqual(reading_period({"fault_event": "A-0", "days_to_fault": 2}, 7), WARNING_WINDOW)
        self.assertEqual(reading_period({"fault_event": "A-0", "days_to_fault": -1}, 7), FAULT)
        self.assertEqual(reading_period({"fault_event": "A-0", "days_to_fault": None}, 7), FAULT)

    def test_percentages(self):
        readings = [
            {"dataset_id": "A-25", "fault_event": None, "health": "green"},
            {"dataset_id": "A-25", "fault_event": None, "health": "red"},
            {"dataset_id": "A-25", "fault_event": None, "health": None},
            {"dataset_id": "A-25", "fault_event": None, "health": "green"},
        ]
        row = colour_mix(readings, 7).iloc[0]
        self.assertEqual(row["readings"], 4)
        self.assertEqual(row["pct_green"], 50.0)
        self.assertEqual(row["pct_red"], 25.0)
        self.assertEqual(row["pct_unscored"], 25.0)


class SmallHelpersTest(unittest.TestCase):
    def test_in_scope(self):
        self.assertTrue(is_in_scope("Generator bearing failure"))
        self.assertTrue(is_in_scope("Gearbox failure"))
        self.assertFalse(is_in_scope("Hydraulic group"))

    def test_markdown_table(self):
        text = markdown_table(pd.DataFrame({"a": [1.23456], "b": [None]}), digits=2)
        self.assertEqual(text.splitlines(), ["| a | b |", "|---|---|", "| 1.23 |  |"])

    def test_features_use_each_parts_own_lag(self):
        self.assertIn("temp_1h_ago", full_eval.features_for("gearbox_bearing_temp"))
        gen = full_eval.features_for("generator_bearing_1_temp")
        self.assertIn("generator_bearing_1_temp_1h_ago", gen)
        self.assertNotIn("temp_1h_ago", gen)

    def test_accuracy_rows_split_before_and_after_fault(self):
        test = pd.DataFrame({"residual": [1.0, -1.0, 5.0], "period": [HEALTHY, WARNING_WINDOW, FAULT]})
        before, after = full_eval.accuracy_rows({"model": "m"}, test)
        self.assertEqual((before["period"], before["readings"], before["mae_c"]), ("before_fault", 2, 1.0))
        self.assertEqual((after["period"], after["readings"], after["mae_c"]), ("after_fault_start", 1, 5.0))


if __name__ == "__main__":
    unittest.main()
