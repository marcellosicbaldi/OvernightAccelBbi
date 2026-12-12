"""Synthetic checks for the Polar PPG filter comparison and hypnodensity timing.

Install requirements-wav2sleep.txt to run the optional inference-pipeline checks.
The fake model returns known logits; no checkpoint or recordings are downloaded.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd

try:
    import torch
    import wav2sleep
except ImportError:
    torch = wav2sleep = None


def notebook_source(marker):
    notebook = json.loads(Path(__file__).with_name("polar.ipynb").read_text(encoding="utf-8"))
    return next("".join(cell["source"]) for cell in notebook["cells"] if marker in "".join(cell["source"]))


class RawChannelTests(unittest.TestCase):
    def test_raw_channel_survives_later_ppg_replacement(self):
        optical = pd.DataFrame({"PPG_0": [-100_000, -99_000], "PPG_1": [1, 2], "Ambient": [7, 8]})
        namespace = {"ppg": optical}
        exec(notebook_source("ppg_raw_0 ="), namespace)
        namespace["ppg"].iloc[:] = 0
        pd.testing.assert_series_equal(namespace["ppg_raw_0"], optical["PPG_0"])


@unittest.skipIf(wav2sleep is None, "Optional wav2sleep dependencies are not installed")
class HypnodensityTimingTests(unittest.TestCase):
    def run_cell(self, duration_s, sampling_rate=55, second_lowcut=0.5):
        # A synthetic optical waveform with a large DC offset, crossing midnight.
        t = np.arange(int(duration_s * sampling_rate)) / sampling_rate
        index = pd.Timestamp("2020-01-01 23:59:40") + pd.to_timedelta(t, unit="s")
        raw = pd.Series(
            -100_000 + 300 * np.sin(2 * np.pi * 1.2 * t) + 80 * np.sin(2 * np.pi * 0.3 * t),
            index=index, name="PPG_0",
        )
        filtered = np.cos(2 * np.pi * 1.2 * t)
        acceleration = pd.DataFrame({"x": t * 0, "y": t * 0 + 1000, "z": t * 0}, index=index)
        original = raw.copy()
        original_filtered = filtered.copy()
        logits = np.array([[1.0, 2.0, -0.5, 0.5], [0.5, -0.5, 2.0, 1.0]], dtype=np.float32)
        captured = []
        # Lower the high cutoff for the low-rate, ten-hour timing fixtures.
        configs = [dict(lowcut=low, highcut=min(8, sampling_rate * 0.4), order=3, method="butterworth")
                   for low in [0.2, second_lowcut]]
        expected_filtered = [-nk.signal_filter(raw.to_numpy(), sampling_rate=sampling_rate, **config)
                             for config in configs]

        class FakeModel:
            num_classes = 4
            valid_signals = ["PPG"]
            signal_encoders = SimpleNamespace(causal=False)

            def __call__(self, signals):
                result = torch.tensor(logits[len(captured)]).reshape(1, 1, 4).repeat(1, 1200, 1)
                captured.append({name: value.detach().cpu().numpy() for name, value in signals.items()})
                return result

        with TemporaryDirectory() as directory:
            raw_csv = Path(directory) / "outputs" / "polar_wav2sleep" / "20200101T235940_ppg0_hypnodensity.csv"
            legacy_filtered_csv = raw_csv.with_name("20200101T235940_ppg0_filtered_hypnodensity.csv")
            raw_csv.parent.mkdir(parents=True)
            for previous in [raw_csv, legacy_filtered_csv]:
                previous.write_text("previous result\n", encoding="utf-8")
            # Later notebook cells may already have overwritten ppg; use preserved raw PPG_0.
            mutable_ppg = raw * 0
            namespace = {
                "np": np, "pd": pd, "plt": plt, "Path": Path, "PROCESSING": Path(directory),
                "nk": nk, "fs_ppg": sampling_rate, "ppg": mutable_ppg,
                "ppg_raw_0": raw, "ppg_filtered": filtered, "acc": acceleration,
            }
            with patch.object(wav2sleep, "load_model", return_value=FakeModel()) as loader, patch.object(plt, "show"):
                source = notebook_source("WAV2SLEEP_MODEL_REVISION =")
                for number, (lowcut, config) in enumerate(zip([0.2, 0.5], configs), start=1):
                    source = source.replace(
                        f'PPG_FILTER_{number} = dict(lowcut={lowcut}, highcut=8, order=3, method="butterworth")',
                        f'PPG_FILTER_{number} = {config!r}', 1,
                    )
                exec(source, namespace)
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(loader.call_args.args, ("hf://joncarter/wav2sleep",))
            self.assertEqual(loader.call_args.kwargs["revision"], "8b6e46ab3ef6e3945282b81f631933c59db0b205")
            results = [namespace["hypnodensity_1"], namespace["hypnodensity_2"]]
            self.assertIs(namespace["hypnodensity"], results[0])
            self.assertIs(namespace["w2s_probabilities"], namespace["w2s_probabilities_1"])
            self.assertEqual(len(set(namespace["w2s_output_csvs"])), 2)
            for number, (result, csv) in enumerate(zip(results, namespace["w2s_output_csvs"]), start=1):
                self.assertTrue(csv.exists())
                self.assertIn(f"_filtered_{number}_", csv.name)
                exported = pd.read_csv(csv)
                np.testing.assert_allclose(exported[namespace["WAV2SLEEP_STAGES"]], result[namespace["WAV2SLEEP_STAGES"]])
                self.assertEqual(len(exported), len(result))
            for previous in [raw_csv, legacy_filtered_csv]:
                self.assertEqual(previous.read_text(encoding="utf-8"), "previous result\n")

        pd.testing.assert_series_equal(raw, original)
        pd.testing.assert_series_equal(namespace["ppg"], original * 0)
        np.testing.assert_array_equal(filtered, original_filtered)
        self.assertEqual(len(captured), 2)
        retained_duration = min(duration_s, 10 * 3600)
        retained = t <= retained_duration
        # Independent reference for interpolation, zero-padding, and global z-score.
        target_seconds = np.arange(1, 10 * 3600 * 1024 // 30 + 1) * 30 / 1024
        stages = ["Wake", "Light", "Deep", "REM"]
        axes = namespace["axes_hypnodensity"]
        self.assertEqual(len(axes), 4)
        self.assertTrue(all(axes[0].get_shared_x_axes().joined(axes[0], ax) for ax in axes[1:]))
        self.assertEqual(len(axes[0].lines[0].get_xdata()), int(retained.sum()))
        self.assertEqual(len(axes[0].lines), 3)
        self.assertEqual(len(axes[1].lines), 2)
        self.assertEqual(len(axes[1].get_legend().get_texts()), 2)
        self.assertFalse(np.allclose(captured[0]["PPG"], captured[1]["PPG"]))
        for number, (result, values, model_input) in enumerate(zip(results, expected_filtered, captured), start=1):
            self.assertEqual(set(model_input), {"PPG"})
            np.testing.assert_array_equal(namespace[f"ppg_filtered_{number}"], values)
            selected_values = values.astype(np.float32)
            expected = np.interp(target_seconds, t[retained], selected_values[retained], left=0, right=0).astype(np.float32)
            expected = (expected.astype(np.float64) - expected.mean(dtype=np.float64)) / expected.std(dtype=np.float64, ddof=1)
            np.testing.assert_allclose(model_input["PPG"][0], expected, atol=5e-6)
            expected_probability = np.exp(logits[number - 1].astype(np.float64))
            expected_probability /= expected_probability.sum()
            np.testing.assert_allclose(result[stages], np.tile(expected_probability, (len(result), 1)), atol=1e-7)
            self.assertEqual(result.index[0], index[0])
            self.assertEqual(result["observed_end"].iloc[-1], index[0] + pd.Timedelta(seconds=retained_duration))
            self.assertEqual(len(result), int(np.ceil(retained_duration / 30)))
            self.assertTrue((np.diff(result.index.asi8) == 30_000_000_000).all())
            self.assertLessEqual(pd.DatetimeIndex(axes[0].lines[0].get_xdata()).max(), result["observed_end"].iloc[-1])
            np.testing.assert_array_equal(axes[1].lines[number - 1].get_ydata(), values[retained])
            self.assertIn(f"Filter {number}:", axes[number + 1].get_title())
            self.assertIn(f"{configs[number - 1]['lowcut']:g}-{configs[number - 1]['highcut']:g} Hz", axes[number + 1].get_title())
            self.assertEqual(len(axes[number + 1].collections), 4)
            cumulative = np.r_[0, expected_probability.cumsum()]
            for stage, collection in enumerate(axes[number + 1].collections):
                plotted_y = collection.get_paths()[0].vertices[:, 1]
                np.testing.assert_allclose([plotted_y.min(), plotted_y.max()], cumulative[stage:stage + 2], atol=1e-7)
        pd.testing.assert_index_equal(results[0].index, results[1].index)
        plt.close(namespace["fig_hypnodensity"])
        return results

    def test_partial_epoch_retains_only_observed_duration(self):
        for result in self.run_cell(65):
            self.assertEqual(list(result["is_complete_epoch"]), [True, True, False])
            np.testing.assert_allclose(result["observed_duration_s"], [30, 30, 5])

    def test_exact_epoch_boundary_does_not_add_padding_epoch(self):
        for result in self.run_cell(60):
            self.assertEqual(list(result["is_complete_epoch"]), [True, True])
            np.testing.assert_allclose(result["observed_duration_s"], [30, 30])

    def test_changed_filter_configuration_reaches_model_and_plot(self):
        self.run_cell(65, second_lowcut=0.8)

    def test_both_filters_discard_samples_beyond_ten_hours(self):
        for result in self.run_cell(10 * 3600 + 65, sampling_rate=4):
            self.assertEqual(len(result), 1200)
            self.assertTrue(result["is_complete_epoch"].all())

    def test_exact_ten_hour_recording_keeps_all_samples(self):
        for result in self.run_cell(10 * 3600, sampling_rate=4):
            self.assertEqual(len(result), 1200)
            self.assertTrue(result["is_complete_epoch"].all())


if __name__ == "__main__":
    unittest.main()
