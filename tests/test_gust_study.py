from unittest import TestCase

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gust_study import (
    BEFORE_FAULT,
    NORMAL,
    READINGS_PER_WINDOW,
    build_windows,
    chart_figure,
    compare,
    measure_window,
    sign_test_p,
    alert_rule_finding,
    format_p,
    takeaway,
    window_ends,
)


def readings(turbine, days, wind=8.0, gust_factor=2.0, start="2023-01-01"):
    count = days * 24 * 6
    return pd.DataFrame({
        "timestamp": pd.date_range(start, periods=count, freq="10min"),
        "turbine_id": turbine,
        "row_id": np.arange(count),
        "wind_speed_avg": wind,
        "gust_factor": gust_factor,
    })


class WindowEndTests(TestCase):
    def test_normal_dataset_gets_back_to_back_weeks(self):
        data = readings(0, 21)
        ends = window_ends(data, None)
        self.assertEqual([group for group, _ in ends], [NORMAL, NORMAL])
        self.assertEqual(ends[0][1], pd.Timestamp("2023-01-08"))
        self.assertEqual(ends[1][1], pd.Timestamp("2023-01-15"))

    def test_fault_dataset_keeps_normal_weeks_clear_of_the_warning_window(self):
        data = readings(0, 30)
        fault_start = pd.Timestamp("2023-01-25")
        ends = window_ends(data, fault_start)
        normal_ends = [end for group, end in ends if group == NORMAL]
        self.assertTrue(all(end <= fault_start - pd.Timedelta(days=7) for end in normal_ends))
        self.assertEqual(ends[-1], (BEFORE_FAULT, fault_start))


class MeasureWindowTests(TestCase):
    def test_counts_gusts_and_strong_share(self):
        data = readings(0, 7)
        data.loc[: READINGS_PER_WINDOW // 4 - 1, "gust_factor"] = 3.0
        data.loc[READINGS_PER_WINDOW // 2:, "gust_factor"] = 1.2
        result = measure_window(data, pd.Timestamp("2023-01-08"), threshold=2.5)
        self.assertEqual(result["readings"], READINGS_PER_WINDOW)
        self.assertAlmostEqual(result["coverage"], 1.0)
        self.assertEqual(result["alert_gust_count"], READINGS_PER_WINDOW // 2)
        self.assertAlmostEqual(result["alert_gust_share"], 0.5)
        self.assertAlmostEqual(result["strong_gust_share"], 0.25)

    def test_light_wind_readings_do_not_count_as_strong_gusts(self):
        data = readings(0, 7, wind=2.0, gust_factor=5.0)
        result = measure_window(data, pd.Timestamp("2023-01-08"), threshold=2.5)
        self.assertEqual(result["windy_readings"], 0)
        self.assertTrue(np.isnan(result["strong_gust_share"]))
        self.assertEqual(result["alert_gust_count"], READINGS_PER_WINDOW)

    def test_window_excludes_its_end_time(self):
        data = readings(0, 8)
        result = measure_window(data, pd.Timestamp("2023-01-08"), threshold=2.5)
        self.assertEqual(result["readings"], READINGS_PER_WINDOW)


class BuildAndCompareTests(TestCase):
    def setUp(self):
        normal = readings(0, 28)
        faulty = readings(1, 35)
        gust_factor = np.where(np.arange(len(faulty)) % 2 == 0, 1.8, 3.0)
        faulty["gust_factor"] = gust_factor
        fault_start = pd.Timestamp("2023-02-04")
        faulty.loc[(faulty["timestamp"] >= fault_start - pd.Timedelta(days=7))
                   & (faulty["timestamp"] < fault_start), "gust_factor"] = 3.0
        self.datasets = {"5": normal, "6": faulty}
        self.fault_starts = {"5": None, "6": fault_start}

    def test_build_windows_marks_groups_and_turbines(self):
        windows = build_windows(self.datasets, self.fault_starts)
        self.assertEqual(set(windows["turbine_id"]), {"A-T0", "A-T1"})
        before = windows[windows["group"] == BEFORE_FAULT]
        self.assertEqual(len(before), 1)
        self.assertEqual(before.iloc[0]["dataset_id"], "A-6")
        self.assertTrue(windows["enough_data"].all())

    def test_fault_week_is_compared_with_its_own_turbine(self):
        windows = build_windows(self.datasets, self.fault_starts)
        result = compare(windows, "strong_gust_share")
        self.assertEqual(result["fault_weeks_compared"], 1)
        self.assertEqual(result["fault_weeks_above_turbine_normal"], 1)
        self.assertEqual(result["fault_weeks"], 1)

    def test_chart_page_contains_takeaway_and_both_groups(self):
        windows = build_windows(self.datasets, self.fault_starts)
        figure = chart_figure(windows)
        self.assertEqual(figure.texts[0].get_text(), "Gust exposure before faults vs normal weeks (Farm A)")
        self.assertEqual(figure.axes[0].get_xlabel(), "Week type")
        self.assertEqual(figure.axes[1].get_ylabel(), "Readings the alert rule calls gusty (%)")
        labels = [label.get_text() for label in figure.axes[0].get_xticklabels()]
        self.assertEqual(labels, ["Normal week (n = 6)", "Week before a fault (n = 1)"])
        self.assertEqual(len(figure.axes), 2)
        plt.close(figure)


class TakeawayTests(TestCase):
    def result(self, above, total, p):
        return {
            "fault_weeks_above_turbine_normal": above,
            "fault_weeks_compared": total,
            "sign_test_p": p,
            "fault_median": 0.12,
            "normal_median": 0.10,
        }

    def test_sign_test_matches_known_values(self):
        self.assertAlmostEqual(sign_test_p(5, 10), 1.0)
        self.assertAlmostEqual(sign_test_p(10, 10), 2 / 1024)
        self.assertIsNone(sign_test_p(0, 0))

    def test_takeaway_wording_follows_the_result(self):
        self.assertTrue(takeaway(self.result(10, 11, 0.01)).startswith("Gustier before faults"))
        self.assertTrue(takeaway(self.result(1, 11, 0.01)).startswith("Calmer before faults"))
        self.assertTrue(takeaway(self.result(6, 11, 1.0)).startswith("No clear gust signal"))
        self.assertIn("Not enough data", takeaway(self.result(0, 0, None)))

    def test_alert_rule_finding_counts_weeks_below_normal(self):
        line = alert_rule_finding(self.result(2, 9, 0.18))
        self.assertIn("7 of 9 fault weeks were below", line)
        self.assertEqual(alert_rule_finding(self.result(0, 0, None)), "")

    def test_small_p_values_are_not_shown_as_zero(self):
        self.assertEqual(format_p(0.0039), "p < 0.01")
        self.assertEqual(format_p(0.51), "p = 0.51")
