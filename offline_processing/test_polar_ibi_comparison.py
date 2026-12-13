"""Frozen previous-detector parity and the Polar notebook's IBI comparison."""
import ast
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ppg_fiducials import get_peak_onset
import ppg_fiducials_legacy


PROCESSING = Path(__file__).parent
FIXTURE = json.loads((PROCESSING / "test_fixtures/legacy_ppg_fiducials.json").read_text(encoding="utf-8"))


def comparison_source():
    nb = json.loads((PROCESSING / "polar.ipynb").read_text(encoding="utf-8"))
    return next("".join(c["source"]) for c in nb["cells"]
                if "# Compare raw foot-to-foot IBI" in "".join(c.get("source", [])))


def fixture_waveform(case):
    t = np.arange(round(case["fs"] * case["duration_s"])) / case["fs"]
    phase = 2*np.pi*case["pulse_hz"]*t + .15*np.sin(2*np.pi*.2*t)
    return (30*np.sin(2*np.pi*.2*t)
            + (50+8*np.cos(2*np.pi*.2*t))*(np.sin(phase)+.15*np.sin(2*phase))
            + np.random.default_rng(case["seed"]).normal(0, .1, len(t)))


class PolarIBIComparisonTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_previous_detector_functions_are_unchanged(self):
        tree = ast.parse(Path(ppg_fiducials_legacy.__file__).read_text(encoding="utf-8"))
        functions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[])
        fingerprint = hashlib.sha256(ast.dump(functions, include_attributes=False).encode()).hexdigest()
        self.assertEqual(fingerprint, FIXTURE["function_ast_sha256"])

    def test_previous_detector_matches_its_original_landmarks(self):
        for case in FIXTURE["cases"]:
            with self.subTest(case=case["name"]):
                peaks, feet = ppg_fiducials_legacy.get_peak_onset(fixture_waveform(case), case["fs"])
                np.testing.assert_array_equal(peaks, case["peaks"])
                np.testing.assert_array_equal(feet, case["feet"])

    def test_notebook_uses_native_interval_times_and_preserves_active_detections(self):
        case = FIXTURE["cases"][1]
        waveform = fixture_waveform(case)
        # A non-nominal physical clock distinguishes timestamp IBIs from index/fs.
        sample_times = pd.Timestamp("2020-01-01", tz="UTC") + pd.to_timedelta(
            np.arange(len(waveform)) / case["fs"] * 1.01, unit="s")
        ppg = pd.Series(waveform, index=sample_times)
        peaks, feet = get_peak_onset(waveform, case["fs"])
        feet_before = feet.copy()
        namespace = {"np": np, "pd": pd, "plt": plt, "ppg": ppg,
                     "ppg_filtered": waveform, "fs_ppg": case["fs"],
                     "sys_feet": feet, "sys_peaks": peaks}
        with patch("IPython.display.display"), patch("matplotlib.pyplot.show"):
            exec(comparison_source(), namespace)
        self.assertIs(namespace["sys_feet"], feet)
        self.assertIs(namespace["sys_peaks"], peaks)
        self.assertIs(namespace["ppg"], ppg)
        np.testing.assert_array_equal(feet, feet_before)
        for name, positions in namespace["ibi_feet_by_detector"].items():
            times = sample_times[positions]
            expected = pd.Series(np.diff(times.asi8) / 1e9,
                                 index=times[:-1] + (times[1:] - times[:-1]) / 2, name="ibi_s")
            pd.testing.assert_series_equal(namespace["ibi_by_detector"][name], expected)
            self.assertEqual(namespace["ibi_comparison_summary"].loc[name, "intervals"], len(positions)-1)
        self.assertEqual(len(namespace["ibi_comparison"]),
                         sum(len(s) for s in namespace["ibi_by_detector"].values()))
        self.assertEqual(len(namespace["ibi_comparison_fig"].axes), 2)


if __name__ == "__main__":
    unittest.main()
