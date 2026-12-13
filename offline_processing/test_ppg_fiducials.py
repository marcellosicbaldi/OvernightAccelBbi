"""MSPTDfast parity with the supplied notebook and pairing/boundary checks."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from ppg_fiducials import MSPTDfast, get_peak_onset


FIXTURE = json.loads((Path(__file__).parent / "test_fixtures/msptdfast_notebook.json").read_text(encoding="utf-8"))


class MSPTDfastTests(unittest.TestCase):
    def test_independent_landmarks_match_unchanged_notebook_outputs(self):
        for case in FIXTURE["cases"]:
            with self.subTest(case=case["name"]):
                t = np.arange(round(case["fs"] * case["duration_s"])) / case["fs"]
                phase = 2*np.pi*case["pulse_hz"]*t + .15*np.sin(2*np.pi*.2*t)
                waveform = (30*np.sin(2*np.pi*.2*t)
                            + (50+8*np.cos(2*np.pi*.2*t))*(np.sin(phase)+.15*np.sin(2*phase))
                            + np.random.default_rng(case["seed"]).normal(0, .1, len(t)))
                peaks, feet = MSPTDfast(waveform, sampling_rate=case["fs"])
                np.testing.assert_array_equal(peaks, case["peaks"])
                np.testing.assert_array_equal(feet, case["feet"])

    def test_short_and_exact_window_inputs_return_original_sample_indices(self):
        fs = 55
        for n in (1, 2, 3, 10, 4*fs, 8*fs, 8*fs+1, 13*fs+17):
            with self.subTest(n=n):
                waveform = np.sin(2*np.pi*np.arange(n)/fs)
                peaks, feet = MSPTDfast(waveform, sampling_rate=float(fs))
                for indices in (peaks, feet):
                    self.assertTrue(all(0 <= i < n for i in indices))
                    self.assertTrue(np.all(np.diff(indices) > 0))
                if n >= 4*fs:
                    self.assertGreaterEqual(len(peaks), n//fs-1)
                    self.assertGreaterEqual(len(feet), n//fs-1)
                    self.assertLess(n - 1 - peaks[-1], 1.5*fs)
                    self.assertLess(n - 1 - feet[-1], 1.5*fs)
                    np.testing.assert_allclose(waveform[peaks], 1, atol=.01)
                    np.testing.assert_allclose(waveform[feet], -1, atol=.01)

    def test_empty_flat_and_insufficient_support_have_no_invented_fiducials(self):
        for waveform in ([], [1], [1, 2], np.zeros(550)):
            with self.subTest(length=len(waveform)):
                self.assertEqual(MSPTDfast(waveform, 55), ([], []))
                peaks, feet = get_peak_onset(waveform, 55)
                self.assertEqual(peaks.dtype.kind, "i")
                self.assertEqual(len(peaks), 0)
                self.assertEqual(len(feet), 0)

    def test_invalid_waveforms_and_rates_are_rejected(self):
        for waveform in ([[1, 2]], [1, np.nan, 2], [1, np.inf, 2]):
            with self.subTest(waveform=waveform), self.assertRaisesRegex(ValueError, "waveform"):
                MSPTDfast(waveform, 55)
        for fs in (True, 0, -55, 55.5, np.nan, np.inf, "55", None):
            with self.subTest(fs=fs), self.assertRaisesRegex(ValueError, "sampling rate"):
                MSPTDfast(np.arange(550), fs)

    def test_pairing_uses_existing_foot_and_highest_peak_in_its_interval(self):
        waveform = np.zeros(40)
        waveform[[3, 12, 14, 16, 20, 25, 32]] = [9, 3, 6, 6, 10, 4, 5]
        # Unpaired leading peak, multiple peaks, a peak coinciding with a foot,
        # a foot with no peak, and a final incomplete interval.
        with patch("ppg_fiducials.MSPTDfast", return_value=([3, 12, 14, 16, 20, 25, 32], [10, 20, 28, 30, 38])):
            peaks, feet = get_peak_onset(waveform, 55)
        np.testing.assert_array_equal(peaks, [14, 25, 32])
        np.testing.assert_array_equal(feet, [10, 20, 30])

    def test_legacy_selector_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "MSPTDfast"):
            get_peak_onset(np.arange(550), 55, peak_detector="PPGdet")


if __name__ == "__main__":
    unittest.main()
