"""Parity with the user's local notebook detector, using synthetic inputs."""
import ast
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

import ppg_fiducials


FIXTURE = json.loads((Path(__file__).parent / "test_fixtures/notebook_ppg_fiducials.json").read_text(encoding="utf-8"))


class NotebookDetectorParityTests(unittest.TestCase):
    def test_functions_match_the_notebook_reference(self):
        tree = ast.parse(Path(ppg_fiducials.__file__).read_text(encoding="utf-8"))
        functions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[])
        fingerprint = hashlib.sha256(ast.dump(functions, include_attributes=False).encode()).hexdigest()
        self.assertEqual(fingerprint, FIXTURE["function_ast_sha256"])

    def test_detected_peaks_and_feet_match_notebook_outputs(self):
        for case in FIXTURE["cases"]:
            with self.subTest(case=case["name"]):
                t = np.arange(round(case["fs"] * case["duration_s"])) / case["fs"]
                phase = 2*np.pi*case["pulse_hz"]*t + .15*np.sin(2*np.pi*.2*t)
                waveform = (30*np.sin(2*np.pi*.2*t)
                            + (50+8*np.cos(2*np.pi*.2*t))*(np.sin(phase)+.15*np.sin(2*phase))
                            + np.random.default_rng(case["seed"]).normal(0, .1, len(t)))
                peaks, feet = ppg_fiducials.get_peak_onset(waveform, case["fs"])
                np.testing.assert_array_equal(peaks, case["peaks"])
                np.testing.assert_array_equal(feet, case["feet"])


if __name__ == "__main__":
    unittest.main()
