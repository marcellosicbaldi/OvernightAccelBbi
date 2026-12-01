"""Synthetic respiration modulation, quiet geometry and missing-data checks."""
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ppg_respiration import (METHODS, RespirationConfig, analyze_respiration, derive_features,
                            extract_period_features, rate_spectrum, respiration_availability,
                            respiration_quiet_periods, respiratory_runs, prepare_measurement_ppg,
                            rate_count_orig, configure_respiration, TIME_COLUMNS, _windows)
from ppg_fiducials import get_peak_onset
from respiration_plots import plot_comparison, plot_example, plot_waveforms, representative_window


START = pd.Timestamp("2020-01-01 23:50", tz="UTC")


def bounds(pairs):
    frame = pd.DataFrame([(START + pd.Timedelta(seconds=a), START + pd.Timedelta(seconds=b))
                          for a, b in pairs], columns=["start", "end"])
    for c in ("start", "end"):
        frame[c] = pd.to_datetime(frame[c], utc=True)
    return frame


def ppg_signal(duration=420, frequency=.2):
    t = np.arange(55 * duration) / 55
    # Independently modulate optical baseline, pulse amplitude, and cardiac phase.
    # Use resolvable PP modulation at the pipeline's 55 Hz detection grid.
    phase = 2 * np.pi * t + .30 * np.sin(2 * np.pi * frequency * t)
    waveform = (1000 + 30 * np.sin(2 * np.pi * frequency * t)
                + (50 + 10 * np.cos(2 * np.pi * frequency * t)) * np.sin(phase))
    return pd.Series(-waveform, index=START + pd.to_timedelta(t, unit="s"))


def features(duration=1400):
    pp = .9 + .025 * np.sin(2 * np.pi * .2 * np.arange(int(duration / .8)) * .9)
    ends = np.cumsum(pp)
    first = ends - pp
    keep = ends + .2 < duration
    pp, ends, first = pp[keep], ends[keep], first[keep]
    peak_t = ends + .18
    return pd.DataFrame({"pp_time": START + pd.to_timedelta((first + ends) / 2, unit="s"),
                         "pp_start": START + pd.to_timedelta(first, unit="s"),
                         "pp_end": START + pd.to_timedelta(ends, unit="s"),
                         "foot_time": START + pd.to_timedelta(ends, unit="s"),
                         "pwa_time": START + pd.to_timedelta(peak_t, unit="s"),
                         "riiv_time": START + pd.to_timedelta((ends + peak_t) / 2, unit="s"),
                         "pp_s": pp, "hr_bpm": 60 / pp, "valid": True, "artifact": False,
                         "RIIV": .2 * np.sin(2 * np.pi * .2 * (ends + peak_t) / 2),
                         "RIAV": 50 + 5 * np.cos(2 * np.pi * .2 * peak_t), "RIFV": pp})


def fake_extractor(table):
    def extract(raw, config):
        part = table.loc[(table.pp_start >= raw.index[0]) & (table.pwa_time <= raw.index[-1])].copy()
        return part.reset_index(drop=True), {}
    return extract


class QuietPeriodTests(unittest.TestCase):
    def test_short_windows_have_the_same_default_beat_density(self):
        short = configure_respiration(window_s=30)
        self.assertEqual(short.required_beats, 15)
        self.assertEqual(RespirationConfig().required_beats, 30)
        self.assertEqual(configure_respiration(RespirationConfig(min_beats=25), window_s=30).required_beats, 25)

    def test_estimator_and_window_options_validate_before_extraction(self):
        for args in ({"estimator": "unknown"}, {"window_s": 32}, {"window_s": True}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                analyze_respiration(ppg_signal(90), bounds([(0,90)]), **args)

    def test_matches_hrv_short_burst_and_post_guard_rules(self):
        quiet, report = respiration_quiet_periods(bounds([(10, 12), (20, 21), (400, 402)]), bounds([(0, 1000)]))
        expected = bounds([(0, 10), (13, 400), (403, 1000)])
        self.assertEqual(list(quiet.start), list(expected.start))
        self.assertEqual(list(quiet.end), list(expected.end))
        self.assertEqual(report["ignored_short_bursts"], 1)
        self.assertEqual(report["retained_bursts"], 2)

    def test_recording_edges_are_explicitly_configurable(self):
        config = RespirationConfig(include_recording_edges=False)
        quiet, _ = respiration_quiet_periods(bounds([(10, 12), (400, 402)]), bounds([(0, 1000)]), config)
        self.assertEqual(len(quiet), 1)
        self.assertEqual(quiet.start.iloc[0], START + pd.Timedelta(seconds=13))
        empty, _ = respiration_quiet_periods(bounds([]), bounds([(0, 1000)]), config)
        self.assertTrue(empty.empty)

    def test_complement_with_no_movements_matches_hrv(self):
        quiet, _ = respiration_quiet_periods(bounds([]), bounds([(0, 1000)]))
        self.assertEqual(quiet.duration_s.sum(), 1000)

    def test_coverage_gaps_and_touching_boundaries_remain_separate(self):
        quiet, _ = respiration_quiet_periods(bounds([]), bounds([(0, 300), (300, 600), (700, 900)]))
        self.assertEqual(len(quiet), 3)
        self.assertEqual(list(quiet.coverage_id), [0, 1, 2])

    def test_configuration_rejects_impossible_settings(self):
        for args in ({"respiratory_band_hz": (.1, 2)}, {"max_window_s": 30},
                     {"max_window_s": 300}, {"step_s": 30}, {"fft_grid_spacing_bpm": 0},
                     {"raw_highpass_hz": 0}, {"raw_highpass_hz": .15}, {"raw_highpass_hz": 8},
                     {"post_burst_guard_s": -1}, {"max_bad_fraction": 1.1},
                     {"filter_edge_guard_s": -1}, {"ppg_fs": 10}, {"min_beats": 2}):
            with self.assertRaises(ValueError):
                RespirationConfig(**args)

    def test_fixed_windows_never_add_an_overlapping_end_anchor(self):
        for size in (30,60):
            config = configure_respiration(window_s=size)
            for duration in (size-1,size,size+1,2*size-1,2*size,2*size+10,3*size):
                windows = _windows(START, START + pd.Timedelta(seconds=duration), config)
                self.assertEqual(len(windows), duration//size)
                for i, (a, b) in enumerate(windows):
                    self.assertEqual((a - START).total_seconds(), i * size)
                    self.assertEqual((b - a).total_seconds(), size)


class FeatureTests(unittest.TestCase):
    def fixture(self):
        t = np.arange(30 * 100) / 100
        waveform = pd.Series(1000 + 10 * np.cos(2 * np.pi * t), index=START + pd.to_timedelta(t, unit="s"))
        ends = np.arange(2, 29)
        table = pd.DataFrame({"pp_start": START + pd.to_timedelta(ends - 1.5, unit="s"),
                              "pp_end": START + pd.to_timedelta(ends - .5, unit="s"),
                              "pp_time": START + pd.to_timedelta(ends - 1, unit="s"),
                              "foot_time": START + pd.to_timedelta(ends - .5, unit="s"),
                              "pwa_time": START + pd.to_timedelta(ends, unit="s"),
                              "pp_s": 1., "valid": True})
        return waveform, table

    def test_baseline_amplitude_and_pp_are_separate_quantities(self):
        raw, table = self.fixture()
        result = derive_features(raw, table)
        np.testing.assert_allclose(result.raw_foot, 990)
        np.testing.assert_allclose(result.raw_peak, 1010)
        np.testing.assert_allclose(result.raw_baseline, 1000)
        np.testing.assert_allclose(result.RIIV, 50)
        self.assertEqual(TIME_COLUMNS["RIIV"], "riiv_time")
        pd.testing.assert_series_equal(result.riiv_time, table.foot_time + pd.Timedelta(seconds=.25),
                                       check_names=False)
        np.testing.assert_allclose(result.RIAV, 20)
        np.testing.assert_allclose(result.RIFV, 1)
        self.assertTrue(result.valid.all())
        pd.testing.assert_series_equal(result.pwa_time, table.pwa_time)
        pd.testing.assert_series_equal(result.pp_time, table.pp_time)

    def test_peak_changes_affect_both_xb1_riiv_and_riav(self):
        raw, table = self.fixture()
        original = derive_features(raw, table)
        changed = raw.copy()
        changed.loc[table.pwa_time] += 20
        updated = derive_features(changed, table)
        np.testing.assert_allclose(updated.raw_foot, original.raw_foot)
        np.testing.assert_allclose(updated.raw_baseline - original.raw_baseline, 10)
        np.testing.assert_allclose(updated.RIIV, 1010 / 40)
        np.testing.assert_allclose(updated.RIAV - original.RIAV, 20)

    def test_xb1_normalization_ignores_invalid_pulses_and_is_scale_invariant(self):
        raw, table = self.fixture()
        table.loc[table.index[-1], "valid"] = False
        raw.loc[table.pwa_time.iloc[-1]] += 2000
        result = derive_features(raw, table)
        np.testing.assert_allclose(result.loc[result.valid, "RIIV"], 50)
        scaled = derive_features(raw * 3, table)
        np.testing.assert_allclose(scaled.RIIV, result.RIIV)

    def test_no_valid_pulses_cannot_produce_normalized_xb1_support(self):
        raw, table = self.fixture()
        table["valid"] = False
        for beats in (table, table.iloc[:0]):
            result = derive_features(raw, beats)
            self.assertFalse(result.valid.any())
            self.assertTrue(result.RIIV.isna().all())
            self.assertFalse(list(respiratory_runs(result)))

    def test_resampling_uses_xb1_midpoint_clock(self):
        table = features(140)
        table["RIIV"] = (table.riiv_time - START).dt.total_seconds() / 20
        raw_run, _ = next(respiratory_runs(table))
        np.testing.assert_allclose(raw_run.RIIV, (raw_run.index - START).total_seconds() / 20,
                                   atol=1e-8)

    def test_provided_waveform_offset_survives_feature_math_but_cancels_from_riav(self):
        raw, table = self.fixture()
        a, b = derive_features(raw, table), derive_features(raw + 10000, table)
        np.testing.assert_allclose(b.raw_baseline - a.raw_baseline, 10000)
        np.testing.assert_allclose(b.RIIV - a.RIIV, 10000 / 20)
        np.testing.assert_allclose(b.RIAV, a.RIAV)
        np.testing.assert_allclose(b.RIFV, a.RIFV)

    def test_fiducials_outside_observed_signal_are_not_extrapolated(self):
        raw, table = self.fixture()
        table.loc[0, "pp_start"] -= pd.Timedelta(seconds=2)
        with self.assertRaises(ValueError):
            derive_features(raw, table)

    def test_a_shifted_pp_clock_cannot_silently_misalign_rifv(self):
        raw, table = self.fixture()
        table["pp_time"] += pd.Timedelta(seconds=.1)
        with self.assertRaisesRegex(ValueError, "Inconsistent pulse pairing"):
            derive_features(raw, table)

    def test_full_shared_pulse_pipeline_removes_dc_and_recovers_modulations(self):
        # Avoid a synthetic rhythm that the retained interval classifier flags
        # as repeating long/short artifacts. Do not relax QC to force recovery.
        table, quality = extract_period_features(ppg_signal(frequency=.17))
        self.assertGreater(len(table), 300)
        self.assertAlmostEqual(table.loc[table.valid, "raw_baseline"].mean(), 0, delta=5)
        runs = list(respiratory_runs(table))
        self.assertTrue(runs)
        longest = max(runs, key=lambda run: len(run[0]))[1].iloc[:240]
        self.assertGreaterEqual(len(longest), 240)
        for method in METHODS:
            metrics, _ = rate_spectrum(longest[method])
            self.assertAlmostEqual(metrics["candidate_rate_bpm"], 10.2, delta=1)

    def test_detector_receives_measurement_ppg_and_xb1_uses_returned_pairs(self):
        raw = ppg_signal(90, frequency=.17)
        measured = prepare_measurement_ppg(raw)
        with patch("polar_ccf.get_peak_onset", wraps=get_peak_onset) as detect:
            table, quality = extract_period_features(raw)
        detect.assert_called_once()
        np.testing.assert_array_equal(detect.call_args.args[0], measured.to_numpy())
        self.assertEqual(quality["ppg_band_hz"], [.08, 8.])
        peaks, feet = get_peak_onset(measured.to_numpy(), 55)
        pd.testing.assert_index_equal(pd.DatetimeIndex(table.foot_time), measured.index[np.asarray(feet)[1:]],
                                      check_names=False)
        feet_values = measured.iloc[np.asarray(feet)[1:]].to_numpy()
        peak_values = measured.iloc[peaks[1:]].to_numpy()
        centres = (feet_values + peak_values) / 2
        amplitude_scale = (peak_values - feet_values)[table.valid].mean()
        np.testing.assert_allclose(table.raw_baseline, centres)
        np.testing.assert_allclose(table.RIIV, centres / amplitude_scale)
        pd.testing.assert_series_equal(table.riiv_time,
                                       table.foot_time + (table.pwa_time - table.foot_time) / 2,
                                       check_names=False)
        np.testing.assert_allclose(table.RIAV, measured.iloc[peaks[1:]].to_numpy()
                                   - measured.iloc[np.asarray(feet)[1:]].to_numpy())
        np.testing.assert_allclose(table.RIFV, np.diff(measured.index[np.asarray(feet)].asi8) / 1e9)

    def test_measurement_bandpass_removes_input_dc_without_changing_pulse_times(self):
        raw = ppg_signal(180)
        original, _ = extract_period_features(raw)
        shifted, _ = extract_period_features(raw + 10000)
        for name in ("foot_time", "pwa_time", "riiv_time", "pp_time", "RIFV"):
            pd.testing.assert_series_equal(original[name], shifted[name])
        np.testing.assert_allclose(original.RIIV, shifted.RIIV, atol=1e-6)
        np.testing.assert_allclose(original.RIAV, shifted.RIAV, atol=1e-6)

    def test_measurement_bandpass_attenuates_slow_drift_but_preserves_respiration(self):
        t = np.arange(55 * 420) / 55
        phase = 2 * np.pi * t + .3 * np.sin(2 * np.pi * .2 * t)
        raw = pd.Series(-(1000 + 150 * np.sin(2 * np.pi * .02 * t)
                          + 30 * np.sin(2 * np.pi * .2 * t) + 50 * np.sin(phase)),
                        index=START + pd.to_timedelta(t, unit="s"))
        table, _ = extract_period_features(raw)
        seconds = (table.riiv_time - START).dt.total_seconds().to_numpy()
        middle = (seconds >= 60) & (seconds < 360) & table.valid.to_numpy()
        x = seconds[middle]
        design = np.column_stack([np.ones(len(x)), np.sin(2*np.pi*.02*x), np.cos(2*np.pi*.02*x),
                                   np.sin(2*np.pi*.2*x), np.cos(2*np.pi*.2*x)])
        # Express normalized XB1 in optical units to compare with input modulation.
        centres = table.RIIV.to_numpy() * table.loc[table.valid, "RIAV"].mean()
        coefficients = np.linalg.lstsq(design, centres[middle], rcond=None)[0]
        self.assertLess(np.linalg.norm(coefficients[1:3]), 1.)
        self.assertAlmostEqual(np.linalg.norm(coefficients[3:5]), 30., delta=3.)


class SpectrumTests(unittest.TestCase):
    def test_zero_padded_grid_preserves_honest_unpadded_spacing(self):
        t = np.arange(240) / 4
        m, spectrum = rate_spectrum(9000 + 2 * np.sin(2 * np.pi * .2 * t) + t * .01)
        self.assertAlmostEqual(m["candidate_rate_bpm"], 12)
        self.assertLessEqual(m["fft_grid_spacing_bpm"], .2)
        self.assertAlmostEqual(m["fft_grid_spacing_bpm"], .05)
        self.assertEqual(m["unpadded_bin_spacing_bpm"], 1)
        self.assertEqual(m["n_fft"], 4800)
        self.assertGreater(m["peak_power_fraction"], .95)
        self.assertGreaterEqual(spectrum.frequency_hz.min(), 9 / 60 - 1e-12)
        self.assertLessEqual(spectrum.frequency_hz.max(), 25 / 60 + 1e-12)

    def test_sub_bin_peak_can_be_sampled_more_finely_without_claiming_new_information(self):
        t = np.arange(240) / 4
        m, _ = rate_spectrum(np.sin(2 * np.pi * (13.37 / 60) * t))
        self.assertAlmostEqual(m["candidate_rate_bpm"], 13.37, delta=.05)
        self.assertEqual(m["unpadded_bin_spacing_bpm"], 1)

    def test_only_complete_sixty_second_windows_are_accepted(self):
        for count in (239, 241, 1200):
            with self.assertRaises(ValueError):
                rate_spectrum(np.sin(np.arange(count)))

    def test_constant_modulation_cannot_generate_a_rate(self):
        with self.assertRaisesRegex(ValueError, "no_modulation_variance"):
            rate_spectrum(np.ones(240) * 1000)

    def test_band_boundary_peak_is_identified(self):
        t = np.arange(240) / 4
        for bpm in (9, 25):
            m, _ = rate_spectrum(np.sin(2 * np.pi * (bpm / 60) * t))
            self.assertAlmostEqual(m["candidate_rate_bpm"], bpm)
            self.assertTrue(m["peak_at_band_boundary"])


class AnalysisTests(unittest.TestCase):
    def analyze(self, table=None, config=RespirationConfig(), **options):
        quiet, _ = respiration_quiet_periods(bounds([(0, 5), (650, 660), (1290, 1300)]), bounds([(0, 1300)]), config)
        return analyze_respiration(ppg_signal(1300), quiet, config,
                                   feature_extractor=fake_extractor(features() if table is None else table), **options)

    def test_both_estimators_and_window_lengths_preserve_geometry_and_rates(self):
        for estimator in ("fft", "count_orig"):
            for size in (30,60):
                with self.subTest(estimator=estimator, size=size):
                    result = self.analyze(estimator=estimator, window_s=size)
                    windows = result["windows"]
                    self.assertFalse(windows.empty)
                    self.assertTrue(windows.duration_s.eq(size).all())
                    self.assertTrue(windows.n_grid_samples.eq(size*4).all())
                    self.assertTrue(windows.estimator.eq(estimator).all())
                    self.assertTrue(windows.min_beats_required.eq(size//2).all())
                    self.assertEqual(result["config"]["step_s"],size)
                    unique = windows.drop_duplicates("window_id").sort_values("start")
                    self.assertTrue((unique.start.iloc[1:].to_numpy()>=unique.end.iloc[:-1].to_numpy()).all())
                    for row in unique.itertuples():
                        period = result["periods"].loc[row.quiet_period_id]
                        self.assertGreaterEqual(row.start,period.start)
                        self.assertLessEqual(row.end,period.end)
                    for method in METHODS:
                        rates=windows.loc[windows.included & windows.method.eq(method),"rate_bpm"]
                        self.assertGreater(len(rates),0)
                        self.assertAlmostEqual(rates.median(),12,delta=.5)
                    if estimator=="count_orig":
                        self.assertTrue(result["spectra"].empty)
                        self.assertTrue(windows.n_fft.isna().all())
                        self.assertFalse(result["cycles"].empty)
                        self.assertFalse(result["extrema"].empty)
                    else:
                        self.assertTrue(result["cycles"].empty)
                        self.assertTrue(windows.n_valid_cycles.isna().all())
                        np.testing.assert_allclose(windows.unpadded_bin_spacing_bpm,60/size)

    def test_count_orig_does_not_apply_spectral_quality_screens(self):
        result=self.analyze(config=RespirationConfig(min_peak_power_fraction=1), estimator="count_orig", window_s=30)
        self.assertTrue(result["windows"].included.any())
        self.assertFalse(result["windows"].exclusion_reason.str.contains("spectral|search_boundary").any())

    def test_count_orig_keeps_out_of_band_candidates_but_withholds_screened_rate(self):
        table=features()
        t=(table.foot_time-START).dt.total_seconds()
        table["RIIV"]=1000+20*np.sin(2*np.pi*.1*t)
        result=self.analyze(table,estimator="count_orig",window_s=60)
        rows=result["windows"].loc[result["windows"].method.eq("RIIV")]
        outside=rows.loc[(rows.candidate_rate_bpm<9)|(rows.candidate_rate_bpm>25)]
        self.assertGreater(len(outside),0)
        self.assertTrue(outside.exclusion_reason.str.contains("rate_outside_respiratory_band").all())
        self.assertTrue(outside.rate_bpm.isna().all())

    def test_overrides_are_immutable_and_refresh_quiet_period_availability(self):
        config=RespirationConfig(estimator="count_orig")
        quiet=bounds([(0,55),(80,200)])
        quiet["long_enough"]=False
        quiet["geometric_windows"]=0
        result=analyze_respiration(ppg_signal(220,frequency=.17),quiet,config, estimator="fft",window_s=30)
        self.assertEqual(config.max_window_s,60)
        self.assertEqual(config.estimator,"count_orig")
        self.assertEqual(result["config"]["estimator"],"fft")
        self.assertEqual(result["periods"].geometric_windows.tolist(),[1,4])
        self.assertTrue(result["periods"].long_enough.all())

    def test_empty_count_orig_result_has_diagnostic_schemas(self):
        result=analyze_respiration(ppg_signal(90),bounds([]),estimator="count_orig",window_s=30)
        self.assertTrue(result["windows"].empty)
        self.assertIn("n_valid_cycles",result["windows"])
        self.assertIn("trough",result["cycles"])
        self.assertIn("retained",result["extrema"])

    def test_representative_plot_supports_time_domain_and_short_spectra(self):
        raw=ppg_signal(180,frequency=.17)
        for estimator in ("fft","count_orig"):
            result=analyze_respiration(raw,bounds([(0,180)]),estimator=estimator,window_s=30)
            figure=plot_example(raw,result)
            figure.canvas.draw()
            title=figure.axes[3].get_title()
            self.assertIn("Count-orig" if estimator=="count_orig" else "30 s",title)
            if estimator=="fft":
                self.assertIn("2/min",title)
            plt.close(figure)

    def test_windows_remain_inside_one_period_and_continuous_run(self):
        result = self.analyze()
        self.assertFalse(result["windows"].empty)
        unique = result["windows"].drop_duplicates("window_id")
        for row in unique.itertuples():
            period = result["periods"].loc[row.quiet_period_id]
            self.assertGreaterEqual(row.start, period.start)
            self.assertLessEqual(row.end, period.end)
            self.assertEqual(row.duration_s, 60)
            self.assertEqual(row.n_grid_samples, 240)
            signal = result["signals"].loc[result["signals"].signal_run_id == row.signal_run_id]
            self.assertGreaterEqual(row.start, signal.time.min())
            self.assertLessEqual(row.end, signal.time.max() + pd.Timedelta(seconds=.25))
        self.assertTrue((result["windows"].groupby("window_id").method.nunique() == 3).all())
        unique = unique.sort_values("start")
        self.assertTrue((unique.start.iloc[1:].to_numpy() >= unique.end.iloc[:-1].to_numpy()).all())

    def test_long_bad_beat_gap_splits_filtering_and_windows(self):
        table = features()
        a, b = START + pd.Timedelta(seconds=200), START + pd.Timedelta(seconds=220)
        table.loc[(table.pp_time >= a) & (table.pp_time < b), "valid"] = False
        for estimator in ("fft","count_orig"):
            for size in (30,60):
                result = self.analyze(table,estimator=estimator,window_s=size)
                for window in result["windows"].itertuples():
                    self.assertFalse(window.start < b and window.end > a)
                for _, run in result["signals"].groupby("signal_run_id"):
                    self.assertFalse(run.time.min() < a and run.time.max() > b)

    def test_short_masked_gap_is_reported_and_quality_threshold_is_applied(self):
        table = features()
        table.loc[150, "valid"] = False
        result = self.analyze(table, RespirationConfig(max_bad_fraction=0))
        self.assertTrue(result["windows"].exclusion_reason.str.contains("flagged_beats").any())
        self.assertTrue((result["windows"].max_beat_gap_s > 1).any())

    def test_beat_sampling_alias_risk_is_flagged(self):
        table = features()
        t = (table.foot_time - START).dt.total_seconds()
        table["RIIV"] = 1000 + 2 * np.sin(2 * np.pi * .4 * t)
        result = self.analyze(table, RespirationConfig(beat_nyquist_safety=.6))
        riiv = result["windows"].loc[result["windows"].method == "RIIV"]
        self.assertTrue(riiv.exclusion_reason.str.contains("nyquist").all())

    def test_weak_or_ambiguous_peak_keeps_candidate_but_withholds_accepted_rate(self):
        table = features()
        t = (table.foot_time - START).dt.total_seconds()
        table["RIIV"] = 1000 + np.sin(2 * np.pi * .2 * t) + np.sin(2 * np.pi * .35 * t)
        result = self.analyze(table, RespirationConfig(min_peak_power_fraction=.95))
        rejected = result["windows"].loc[(result["windows"].method == "RIIV") & ~result["windows"].included]
        self.assertTrue(rejected.candidate_rate_bpm.notna().all())
        self.assertTrue(rejected.rate_bpm.isna().all())
        self.assertTrue(rejected.exclusion_reason.str.contains("weak_spectral").all())

    def test_frequency_estimation_uses_filtered_modulation(self):
        table = features()
        t = (table.foot_time - START).dt.total_seconds()
        # The stronger unfiltered component is near the lower filter edge;
        # filtering makes the 15/min component dominate.
        table["RIIV"] = 1000 + 20 * np.sin(2 * np.pi * .16 * t) + 18 * np.sin(2 * np.pi * .25 * t)
        result = self.analyze(table)
        riiv = result["windows"].loc[result["windows"].method == "RIIV"]
        self.assertAlmostEqual(riiv.candidate_rate_bpm.median(), 15, delta=.15)

    def test_equal_period_summary_and_unique_duration_are_distinct_from_window_counts(self):
        result = self.analyze()
        summary = respiration_availability(result)
        np.testing.assert_allclose(summary.unique_covered_min, summary.summed_window_min_counts_overlap)
        self.assertTrue((summary.contributing_quiet_periods > 0).all())
        self.assertEqual(result["period_rates"].groupby(["quiet_period_id", "method"]).size().max(), 1)

    def test_empty_results_and_plotting(self):
        quiet, _ = respiration_quiet_periods(bounds([]), bounds([]))
        result = analyze_respiration(ppg_signal(), quiet)
        self.assertTrue(result["windows"].empty)
        self.assertIsNone(representative_window(result))
        self.assertEqual(respiration_availability(result).included_windows.sum(), 0)
        for figure in (plot_example(ppg_signal(), result), plot_waveforms(result), plot_comparison(result)):
            figure.canvas.draw()
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
