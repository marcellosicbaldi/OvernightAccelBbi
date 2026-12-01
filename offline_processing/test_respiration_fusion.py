"""Modified fusion thresholds, QC support, alignment and recording plots."""
import copy
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ppg_respiration import METHODS, analyze_respiration, fuse_respiration
from respiration_plots import plot_recording
from test_ppg_respiration import START, bounds, ppg_signal


def result_with_rates(values, included=None):
    flags = included if included is not None else [True] * 3
    rows = [{"window_id": 0, "quiet_period_id": 2, "signal_run_id": 4,
             "estimator": "fft", "start": START, "end": START + pd.Timedelta(seconds=60),
             "duration_s": 60, "method": method, "rate_bpm": value, "included": flag}
            for method, value, flag in zip(METHODS, values, flags)]
    return {"windows": pd.DataFrame(rows)}


class FusionTests(unittest.TestCase):
    def test_riav_rifv_pair_overrides_large_three_method_disagreement(self):
        row = fuse_respiration(result_with_rates([24., 12., 12.25])).iloc[0]
        self.assertTrue(row.included)
        self.assertEqual(row.rate_bpm, 12.125)
        self.assertEqual(row.selected_methods, "RIAV;RIFV")
        self.assertEqual(row.fusion_rule, "riav_rifv_pair")
        self.assertGreater(row.std_bpm, 3)

    def test_other_two_pairs_cannot_rescue_three_method_disagreement(self):
        for values in ([12., 12.25, 24.], [12., 24., 12.25]):
            with self.subTest(values=values):
                row = fuse_respiration(result_with_rates(values)).iloc[0]
                self.assertFalse(row.included)
                self.assertTrue(np.isnan(row.rate_bpm))
                self.assertEqual(row.exclusion_reason, "method_disagreement")

    def test_all_three_agreement_has_priority_over_pair_agreement(self):
        row = fuse_respiration(result_with_rates([12., 12.375, 12.5])).iloc[0]
        self.assertEqual(row.selected_methods, "RIIV;RIAV;RIFV")
        self.assertEqual(row.fusion_rule, "three_method_agreement")
        self.assertAlmostEqual(row.rate_bpm, (12 + 12.375 + 12.5) / 3)

    def test_one_breath_spread_is_inclusive_and_method_order_independent(self):
        result = result_with_rates([12., 12.5, 13.])
        result["windows"] = result["windows"].iloc[::-1]
        row = fuse_respiration(result).iloc[0]
        self.assertEqual(row.selected_methods, "RIIV;RIAV;RIFV")
        self.assertEqual(row.three_method_spread_bpm, 1.)
        self.assertEqual(row.rate_bpm, 12.5)
        # A spread just above 1 must proceed to the RIAV/RIFV rule.
        above = fuse_respiration(result_with_rates([11.99, 12.5, 13.])).iloc[0]
        self.assertEqual(above.fusion_rule, "riav_rifv_pair")
        self.assertEqual(above.rate_bpm, 12.75)
        # Decimal subtraction at an inclusive boundary must not reject equality.
        decimal = fuse_respiration(result_with_rates([15.6, 16.1, 16.6]),
                                   pair_threshold_bpm=0, std_threshold_bpm=0).iloc[0]
        self.assertEqual(decimal.fusion_rule, "three_method_agreement")

    def test_riav_rifv_pair_threshold_is_inclusive(self):
        row = fuse_respiration(result_with_rates([24., 12., 12.5])).iloc[0]
        self.assertTrue(row.included)
        self.assertEqual(row.pair_difference_bpm, .5)
        self.assertEqual(row.fusion_rule, "riav_rifv_pair")
        self.assertEqual(row.rate_bpm, 12.25)
        decimal = fuse_respiration(result_with_rates([24., 15.6, 16.1])).iloc[0]
        self.assertEqual(decimal.fusion_rule, "riav_rifv_pair")
        boundary = fuse_respiration(result_with_rates([24., 12., 12.5001])).iloc[0]
        self.assertFalse(boundary.included)
        self.assertEqual(boundary.exclusion_reason, "method_disagreement")

    def test_sample_sd_threshold_is_inclusive(self):
        row = fuse_respiration(result_with_rates([9., 12., 15.])).iloc[0]
        self.assertEqual(row.std_bpm, 3.)
        self.assertTrue(row.included)
        self.assertEqual(row.rate_bpm, 12.)
        self.assertEqual(row.fusion_rule, "three_method_std")

    def test_close_riiv_pair_can_only_contribute_through_three_method_sd(self):
        row = fuse_respiration(result_with_rates([12., 12.25, 15.])).iloc[0]
        self.assertEqual(row.fusion_rule, "three_method_std")
        self.assertEqual(row.selected_methods, "RIIV;RIAV;RIFV")
        self.assertAlmostEqual(row.rate_bpm, (12 + 12.25 + 15) / 3)

    def test_sample_sd_not_population_sd_controls_rejection(self):
        values = [9., 12., 16.]
        self.assertLess(np.std(values, ddof=0), 3)
        row = fuse_respiration(result_with_rates(values)).iloc[0]
        self.assertGreater(row.std_bpm, 3)
        self.assertFalse(row.included)
        self.assertTrue(np.isnan(row.rate_bpm))
        self.assertEqual(row.exclusion_reason, "method_disagreement")

    def test_missing_or_nonfinite_riiv_still_allows_riav_rifv_pair(self):
        for riiv in (np.nan, np.inf, -np.inf):
            with self.subTest(riiv=riiv):
                row = fuse_respiration(result_with_rates([riiv, 12., 12.25])).iloc[0]
                self.assertEqual(row.n_available, 2)
                self.assertEqual(row.rate_bpm, 12.125)
                self.assertTrue(np.isnan(row.std_bpm))
                self.assertTrue(np.isnan(row.three_method_spread_bpm))
        missing_row = result_with_rates([np.nan, 12., 12.25])
        missing_row["windows"] = missing_row["windows"].iloc[1:]
        self.assertEqual(fuse_respiration(missing_row).iloc[0].rate_bpm, 12.125)

    def test_missing_riav_or_rifv_prevents_other_pair_fusion(self):
        for values in ([12., 12.25, np.nan], [12., np.nan, 12.25]):
            with self.subTest(values=values):
                row = fuse_respiration(result_with_rates(values)).iloc[0]
                self.assertFalse(row.included)
                self.assertTrue(np.isnan(row.rate_bpm))

    def test_qc_rejected_riiv_does_not_block_riav_rifv_agreement(self):
        row = fuse_respiration(result_with_rates([24., 12., 12.25], [False, True, True])).iloc[0]
        self.assertEqual(row.fusion_rule, "riav_rifv_pair")
        self.assertEqual(row.rate_bpm, 12.125)
        self.assertTrue(np.isnan(row.RIIV_rate_bpm))

    def test_qc_rejected_method_cannot_rescue_a_window(self):
        result = result_with_rates([24., 12., 12.25], [True, False, True])
        result["windows"]["candidate_rate_bpm"] = [24., 12., 12.25]
        row = fuse_respiration(result).iloc[0]
        self.assertFalse(row.included)
        self.assertTrue(np.isnan(row.RIAV_rate_bpm))
        self.assertEqual(row.exclusion_reason, "no_riav_rifv_agreement_and_missing_estimate")

    def test_missing_values_do_not_enable_a_two_method_sd_fallback(self):
        for values in ([np.nan, 12., 12.5001], [12., np.nan, np.nan], [np.nan] * 3):
            with self.subTest(values=values):
                row = fuse_respiration(result_with_rates(values)).iloc[0]
                self.assertFalse(row.included)
                self.assertTrue(np.isnan(row.rate_bpm))

    def test_custom_thresholds_are_recorded(self):
        fused = fuse_respiration(result_with_rates([24., 12., 12.75]), spread_threshold_bpm=.75,
                                 pair_threshold_bpm=1, std_threshold_bpm=2)
        self.assertEqual(fused.iloc[0].rate_bpm, 12.375)
        self.assertEqual(fused.attrs["pair_threshold_bpm"], 1)
        self.assertEqual(fused.attrs["std_threshold_bpm"], 2)
        self.assertEqual(fused.attrs["spread_threshold_bpm"], .75)
        self.assertEqual(fused.attrs["pair_methods"], ["RIAV", "RIFV"])
        for options in ({"pair_threshold_bpm": -1}, {"pair_threshold_bpm": np.nan},
                        {"spread_threshold_bpm": -1}, {"spread_threshold_bpm": np.inf},
                        {"std_threshold_bpm": -1}, {"std_threshold_bpm": np.inf}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                fuse_respiration(result_with_rates([12., 13., 14.]), **options)

    def test_function_preserves_input_and_does_not_mix_windows(self):
        result = result_with_rates([24., 12., 12.25])
        second = result_with_rates([10., 18., 18.25])["windows"]
        second["window_id"], second["quiet_period_id"], second["signal_run_id"] = 1, 3, 5
        second["start"] += pd.Timedelta(seconds=120)
        second["end"] += pd.Timedelta(seconds=120)
        result["windows"] = pd.concat([result["windows"], second], ignore_index=True).sample(frac=1, random_state=8)
        original = copy.deepcopy(result)
        fused = fuse_respiration(result)
        pd.testing.assert_frame_equal(result["windows"], original["windows"])
        self.assertEqual(fused.window_id.tolist(), [0, 1])
        self.assertEqual(fused.quiet_period_id.tolist(), [2, 3])
        self.assertEqual(fused.rate_bpm.tolist(), [12.125, 18.125])

    def test_duplicate_or_misaligned_method_windows_are_rejected(self):
        duplicate = result_with_rates([12., 13., 14.])
        duplicate["windows"] = pd.concat([duplicate["windows"], duplicate["windows"].iloc[:1]])
        with self.assertRaisesRegex(ValueError, "one estimate"):
            fuse_respiration(duplicate)
        for column, value in (("start", START + pd.Timedelta(seconds=30)),
                              ("quiet_period_id", 9), ("signal_run_id", 9), ("estimator", "count_orig")):
            result = result_with_rates([12., 13., 14.])
            result["windows"].loc[0, column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "same window"):
                fuse_respiration(result)

    def test_empty_analysis_output_keeps_exportable_schema(self):
        result = result_with_rates([12., 13., 14.])
        result["windows"] = result["windows"].iloc[:0]
        fused = fuse_respiration(result)
        self.assertTrue(fused.empty)
        self.assertIn("rate_bpm", fused)
        self.assertIn("fusion_rule", fused)
        self.assertEqual(fused.included.dtype, bool)


class FusionIntegrationTests(unittest.TestCase):
    def test_both_estimators_and_window_lengths_feed_fusion(self):
        raw = ppg_signal(180, frequency=.17)
        for estimator in ("fft", "count_orig"):
            for size in (30, 60):
                with self.subTest(estimator=estimator, size=size):
                    result = analyze_respiration(raw, bounds([(0, 180)]), estimator=estimator, window_s=size)
                    fused = fuse_respiration(result)
                    self.assertEqual(len(fused), result["windows"].window_id.nunique())
                    self.assertTrue(fused.duration_s.eq(size).all())
                    self.assertTrue(fused.estimator.eq(estimator).all())
                    self.assertTrue(fused.included.any())
                    np.testing.assert_allclose(fused.loc[fused.included, "rate_bpm"], 10.2, atol=.5)

    def test_recording_panels_and_gaps_follow_fusion_decisions(self):
        raw = ppg_signal(180, frequency=.17)
        result = analyze_respiration(raw, bounds([(0, 180)]), window_s=30)
        fusion = fuse_respiration(result)
        self.assertGreaterEqual(len(fusion), 3)
        fusion.loc[1, ["rate_bpm", "included"]] = [np.nan, False]
        detection = {"bursts": bounds([(65, 68)])}  # ACC samples are no longer needed.
        fig = plot_recording(detection, result, raw, fusion=fusion)
        fig.canvas.draw()
        self.assertEqual(len(fig.axes), 3)
        self.assertIn("PPG", fig.axes[0].get_ylabel())
        self.assertEqual({line.get_label() for line in fig.axes[1].lines}, set(METHODS))
        self.assertEqual(fig.axes[2].get_ylabel(), "Fused breaths/min")
        self.assertEqual(len(fig.axes[0].patches), 1)
        line = fig.axes[2].lines[0]
        self.assertTrue(np.isnan(line.get_ydata()[1]))
        pd.testing.assert_index_equal(pd.DatetimeIndex(line.get_xdata()),
                                      pd.DatetimeIndex(fusion.start + (fusion.end - fusion.start) / 2),
                                      check_names=False)
        plt.close(fig)

    def test_empty_recording_fusion_displays_no_estimate(self):
        raw = ppg_signal(90, frequency=.17)
        result = analyze_respiration(raw, bounds([]), window_s=30)
        fig = plot_recording({"bursts": bounds([])}, result, raw)
        fig.canvas.draw()
        self.assertFalse(fig.axes[2].lines)
        self.assertIn("No windows", fig.axes[2].texts[0].get_text())
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
