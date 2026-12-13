<p align="center">
  <img src="docs/assets/hammock-logo.png" alt="Hammock logo" width="320">
</p


[![Python tests](https://github.com/marcellosicbaldi/OvernightAccelBbi/actions/workflows/python-tests.yml/badge.svg)](https://github.com/marcellosicbaldi/OvernightAccelBbi/actions/workflows/python-tests.yml)
[![Release](https://img.shields.io/github/v/release/marcellosicbaldi/OvernightAccelBbi)](https://github.com/marcellosicbaldi/OvernightAccelBbi/releases)

# Hammock

**Consumer-grade wearables (Apple Watch, Whoop, Oura, Garmin, ...) describe sleep using categories such as awake, light sleep, deep sleep, and REM.**

These categories come from **polysomnography (PSG)**, the clinical gold standard for studying sleep, which uses brain activity and other neurophysiological signals to define sleep stages. But wrist wearables do not directly measure these signals.

So, why should we fit those signals (that, by the way, are not even recorded by PSG) into PSG-defined boxes?

Instead of asking:

> *Can a wearable reproduce PSG sleep stages?*

this project asks:

> **What can we measure directly and reliably from accelerometry and photoplethysmography during sleep?**

## Two ways to describe the night

```mermaid
flowchart LR
    subgraph staging["Standard wearable sleep assessment"]
        direction TB
        signals["ACC + PPG"] --> features["Feature extraction"]
        features --> model["Sleep-stage model"]
        model --> wake["Wake"]
        model --> nrem["NREM"]
        model --> rem["REM"]
    end

    subgraph hammock["Hammock: nocturnal phenotyping"]
        direction TB
        night["NIGHT"] --> movement["MOVEMENT EVENTS"]
        night --> quiet["QUIET PERIODS"]
        movement --> event["ACC defines the event"]
        quiet --> stillness["ACC confirms stillness"]
        event --> response["HR response<br/>PWA response (with raw PPG)<br/>Recovery<br/>Latency"]
        stillness --> bbi["Reliable BBI"]
        bbi --> hrv["HRV"]
        response ---> history["Physiological history"]
        hrv --> history
        history --> motor["MOTOR HISTORY"]
        history --> cardiac["CARDIAC HISTORY"]
        motor --> phenotype["NOCTURNAL PHENOTYPE"]
        cardiac --> phenotype
    end

    staging ~~~ hammock

    classDef stage fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef movementBranch fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef quietBranch fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    classDef shared fill:#082f49,stroke:#38bdf8,color:#ffffff
    class signals,features,model,wake,nrem,rem stage
    class movement,event,response,motor movementBranch
    class quiet,stillness,bbi,hrv,cardiac quietBranch
    class night,history,phenotype shared
    style staging fill:#f8fafc,stroke:#94a3b8,color:#0f172a
    style hammock fill:#f0fdfa,stroke:#0d9488,color:#134e4a
```

ACC = accelerometry; PPG = photoplethysmography; BBI = beat-to-beat interval;
HRV = heart rate variability; PWA = pulse-wave amplitude. PWA responses are a
potential extension requiring raw PPG, which the current Garmin recorder does not collect.

## A different view of the night

The framework separates the night into two physiological conditions:

### Movement events

Accelerometry identifies nocturnal movements and quantifies their timing, duration and intensity. Around each movement, cardiac signals can be used to characterize the associated heart rate (HR) response:

**movement → HR response → peak → recovery**

With raw PPG, this can potentially be extended to pulse-wave amplitude and other vascular features. During movements, HRV cannot be extracted reliably due to motion artifacts. Rather than forcing HRV estimates where signal quality is poor, the movement itself becomes the event of interest.

### Quiet periods

When the wrist is still and beat-to-beat intervals are reliable, the same signals can be used to characterize autonomic regulation:

**quiet period → BBI → HRV**

This allows the night to be described through both:

**Motor history** — when and how the body moved

**Cardiac history** — autonomic state during quiet periods and cardiovascular responses to movement

## From sleep staging to nocturnal phenotyping

The goal is not to replicate PSG on the wrist. The goal to extract physiological metrics that can be actually measured by wrist-wearables:

- movement burden and intensity
- cardiovascular reactivity to movement
- response and recovery dynamics
- quiet-period HRV
- motor–cardiac coupling
- within-person changes over time

Together, these signals may define **new nocturnal phenotypes** designed for continuous, real-world monitoring rather than for reproducing laboratory sleep staging.

---



## Get started with the analysis

Use **Python 3.12**. From a terminal:

```sh
git clone https://github.com/marcellosicbaldi/OvernightAccelBbi.git
cd OvernightAccelBbi
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` in Windows PowerShell,
or `source .venv/bin/activate` on macOS/Linux), then install:

```sh
python -m pip install -r offline_processing/requirements-notebooks.txt
```

Copy `offline_processing/paths.example.json` to
`offline_processing/paths.local.json` and set the paths to your own FIT recording
and diary. Relative paths resolve against `offline_processing/`. Local paths and
recordings are ignored by Git. Environment variables `OVERNIGHT_FIT_PATH`,
`OVERNIGHT_REORIENTATION_FIT_PATH`, and `OVERNIGHT_DIARY_PATH` can override the file.

Launch Jupyter from the repository root:

```sh
python -m jupyterlab
```

- Start with [load_fit_test.ipynb](offline_processing/load_fit_test.ipynb) for
  recording inspection, diary cropping, bursts, recorded-HR responses, and HRV.
- Use [batch_raw_export.ipynb](offline_processing/batch_raw_export.ipynb) to export
  all recordings to `garmin_processed_new/<recording>/`. It saves only raw XYZ
  acceleration cropped from diary `lightsoff` to `wakeup`, and the full recording's
  original BBI snapshot fields, in two Parquet files. Optional previews show raw
  acceleration above BBI with both diary boundaries marked; review can pause
  before each save. Set `START_FROM` to a recording filename to start there
  (inclusive), or use `RECORDING_NAMES` to select individual files. Existing
  exports are skipped unless `OVERWRITE=True`; no filtering or HRV analysis is applied.
- Use [across_nights.ipynb](offline_processing/across_nights.ipynb) for one subject's
  processed SPT crops: nightly movement/HR trends, common AUC tertiles, equal-night
  response curves, and burst-level and nightly-average correlations. Set
  `PROCESSED_ROOT` in the notebook or `OVERNIGHT_PROCESSED_ROOT` in the environment.
  It reads saved acceleration and recorded-HR parquet files, recomputes bursts,
  and writes private tables under `offline_processing/outputs/across_nights/`.
  No recovery metric is included. Use a recent PyArrow reader for these exports
  (validated with PyArrow 23; version 19 failed to read the current files).
- Use [lids.ipynb](offline_processing/lids.ipynb) for nightly Garmin envelope–LIDS
  curves, cosine-fit parameters, and a four-cycle average normalized to each
  night's fitted period. It reads the same SPT-cropped acceleration parquets;
  see [method and usage](offline_processing/LIDS.md) for the envelope adaptation,
  missing-data rules, phase convention, and private outputs.
- Use [nightly_hr_hrv.ipynb](offline_processing/nightly_hr_hrv.ipynb) for HR and
  quiet-period HRV across all saved SPT crops. It computes non-overlapping
  one-minute HR/RMSSD/lnRMSSD and five-minute RMSSD updated every minute, with
  nightly summaries, heatmaps, onset/wake/SPT-percentage alignments, and early-to-late
  comparisons. HRV windows cannot cross saved quiet segments or BBI delivery runs;
  the adjustable interpolation limit defaults to 5%. Quiet-period definitions
  inherit the original export settings, including ignored short bursts. Set
  `OVERNIGHT_PROCESSED_ROOT` or edit `ROOT`; private outputs remain under
  `offline_processing/outputs/nightly_hr_hrv/`. No SDNN is computed.
- Use [wrist_reorientation_hr.ipynb](offline_processing/wrist_reorientation_hr.ipynb)
  for exploratory wrist-orientation comparisons. This notebook uses HR derived
  from BBI callbacks; the main notebook uses FIT-recorded HR for event responses.
- Use [polar_hypnodensity.ipynb](offline_processing/polar_hypnodensity.ipynb) for
  experimental PPG-only wav2sleep staging and Captum interpretation. It defaults
  to filtered Polar PPG and compares local Integrated Gradients and occlusion
  references while keeping the full-night input. Install the optional
  `offline_processing/requirements-captum.txt`; generated results stay local.
- Use [polar_quiet_ccf.ipynb](offline_processing/polar_quiet_ccf.ipynb) for Polar
  beat-to-beat HR and pulse period versus PPG amplitude cross-correlation in
  buffered interburst periods. It follows the Silvani et al. (2008) 5-minute /
  1-minute-step, 4 Hz, ±25 s protocol, with unfiltered and zero-phase low-pass
  comparisons, window QC, equal-quiet-period summaries, CSV exports, and figures.
  It analyzes the whole recording with sleep explicitly unverified. Configure
  `verity_sense_path` through the existing local paths file; results stay under
  `offline_processing/outputs/polar_quiet_ccf/`. PWA is not blood pressure and
  PPG pulse period is not ECG RR; overlapping windows are not independent.
- Use [respiration.ipynb](offline_processing/respiration.ipynb) to compare
  pulse-centre intensity variation (RIIV / RRest XB1), pulse amplitude modulation (RIAV), and pulse-period
  variation (RIFV) as PPG-derived respiratory signals. It uses the HRV quiet
  policy (bursts ≥2 s, +1 s guard) with complete, non-overlapping 30- or 60-second
  windows. `analyze_respiration(..., estimator="fft", window_s=60)` keeps the
  frequency-based default; `estimator="count_orig", window_s=30` selects
  time-domain cycle estimation. Both parameters can also be set in the notebook.
  RIIV and RIAV are measured on PPG filtered at 0.08–8 Hz using a
  third-order Butterworth applied forward/backward for zero phase. The shared
  `ppg_fiducials.MSPTDfast` matches the supplied `polar_hr_r2_v2.ipynb`
  detector (2024/v1, 8-second windows). `get_peak_onset` pairs each detected
  foot with the highest detected peak before the next foot; unpaired landmarks
  are omitted. Respiration detects and measures pulses on this same 0.08–8 Hz
  waveform. Polar and quiet-period CCF also use the shared MSPTDfast detector.
  RIIV is the mean of each foot and subsequent peak, normalized by the mean
  amplitude of valid pulses within that quiet period, at the foot–peak time
  midpoint. Beat exports retain `raw_baseline` in optical units and `riiv_time`;
  saved RIIV values are dimensionless.
  Respiratory-signal filtering
  and FFT peak search use 9–25 breaths/min. Count-orig rates outside the band are
  flagged, with detected extrema and accepted cycles saved for inspection.
  Zero padding gives a 0.05 breaths/min FFT grid; unpadded spacing is 2/min for
  30 s and 1/min for 60 s. Default beat support scales to 15/30 beats respectively;
  explicit `min_beats` values remain fixed. Configure `verity_sense_path`; waveforms,
  spectra, rate/QC CSVs and comparisons stay under
  `offline_processing/outputs/respiration/` with estimator/window-specific names.
  Count-orig is adapted from RRest v2.0 (GPL-3.0-or-later; see the module and
  `offline_processing/licenses/RRest-GPL-3.0.txt`). It uses our current signal
  preprocessing and does not reproduce the full RRest benchmark.
  `fusion = fuse_respiration(result)` separately combines QC-passing rates:
  first average all three if their maximum–minimum spread is ≤1 breath/min;
  otherwise average RIAV/RIFV only if their difference is ≤0.5 breaths/min;
  otherwise require all three and use their mean if sample SD is ≤3 breaths/min.
  Other windows remain NaN. The RIAV/RIFV pair can supply a rate without RIIV;
  the two other pairs cannot. All three thresholds are configurable keyword
  arguments. This is a modified
  fusion rule, not RRest's original SmartFusion. The notebook exports
  `fused_window_rates.csv` with contributing methods and decision diagnostics.
  `plot_recording(detection, result, raw_ppg, fusion=fusion)` shows filtered PPG
  with movement bursts, the three method rates, and the final fused rate.
  Sleep is unverified, and method agreement is not reference respiratory accuracy.
- The diary workbook needs `Date`, `lightsoff`, and `wakeup` columns. `Date` is the
  date of lights off, including after-midnight entries. The interval is time in
  bed, not independently confirmed sleep.

After diary cropping, the main notebook scores **VH2015 z-angle sleep/wake**.
Set `ANALYSIS_WINDOW` to `"whole"` (default: the entire diary-cropped night),
`"sleep_only"`, or `"wake_only"` before running burst and HR analysis.
`MIN_WAKE_EPISODE_SECONDS = None` retains every detected wake episode; a numeric
minimum in seconds reclassifies shorter wake runs as sleep. Complete bursts are
detected before selection: **any positive overlap with counted wake makes the
entire burst wake**, so no sleep-side fragment enters sleep results. Selected
intervals stay separate through HR interpolation, response windows and HRV
cleaning. See [VH2015 method and window selection](docs/VH2015_WINDOWS.md).

The main notebook uses the adapted **GP_pipeline** HRV workflow: quiet segments
of 1-5 minutes, 5-minute windows with 1-minute steps for longer segments,
single-pass artifact classification, and linear interval cleaning. Raw BBIs,
repairs, and excluded windows remain inspectable. See
[HRV method, defaults, and provenance](docs/HRV_PIPELINE.md) for the Garmin adaptations.

Personal FIT files, diaries, saved notebook outputs, and derived health data are
not distributed. Running a full notebook requires your own compatible recording;
the regression tests use synthetic inputs and need no personal dataset.

To inspect BBI recovery without a notebook:

```sh
python offline_processing/fit_bbi.py path/to/recording.fit
```

To compare nightly H10 ECG, Verity Sense PPG, and EmbracePlus PPG exports, open
[`nightly_signals.ipynb`](offline_processing/nightly_signals.ipynb), or run:

```sh
python -m pip install -r offline_processing/requirements-notebooks.txt
python offline_processing/nightly_signals.py path/to/night_data_export
```

This opens one **Qt5Agg** window per diary-defined night, with three subplots on
shared local-time axes. Diary windows and timestamp timezones come from the
Parquet export metadata. Missing sensor recordings are labeled; gaps remain
visible. Values retain their exported units. Overview drawing keeps block minima
and maxima, and zooming redraws from the original samples. Add `--save-dir` with
a local output directory to also save overview PNGs. For the notebook, configure
`night_data_export_path` in the ignored `offline_processing/paths.local.json`
or set `OVERNIGHT_NIGHT_DATA_EXPORT_PATH`.

## Watch app

The current targets are **Garmin Instinct 3 AMOLED 45 mm and 50 mm**, with Connect IQ
API level 5.1.0 or later. Recorder firmware is **v1.1.2**.

Install the Garmin Connect IQ SDK and use your own developer signing key. On Windows:

```powershell
.\scripts\build.ps1 -SdkPath 'C:\path\to\connectiq-sdk' -KeyPath 'C:\path\to\developer_key'
```

The build script also reads `GARMIN_SDK_HOME` and `GARMIN_DEVELOPER_KEY`, and can
discover the SDK selected in SDK Manager. Source releases do not include signed
binaries. See [build, installation, and FIT schema documentation](docs/WATCH_APP.md)
for recording controls, sideloading, and device checks.

## Interpretation and current limits

- SensorLogger controls native FIT acceleration sampling; the 25 Hz callback
  request is separate. Approximately 100 Hz has been observed in local recordings,
  but every input needs timing and unit checks.
- Acceleration values may need explicit mg-to-g conversion despite their FIT unit
  labels. The main notebook currently uses a **40 mg** burst threshold; the
  reorientation notebook uses **20 mg**. Neither threshold is validated here for
  this Garmin pipeline.
- The current shared HR analysis uses **-20 through +49 s** around onset and a
  **15-s baseline [-20, -5)**. These are adaptations of the reference paper's
  shorter epoch and baseline. Both notebooks require 30-second gaps between
  movements and exclude subsequent movements anywhere through +49 s.
- BBI callback arrival times are approximate; they are not exact beat timestamps.
  Complete recovery of delivered intervals does not prove complete physiological
  beat coverage, normal-to-normal intervals, or a verified sensor source.
- HRV cleaning and quality screens are exploratory for Garmin BBIs. GP defaults
  ignore movements shorter than 2 s when forming quiet periods and impose no
  repair-fraction cutoff; inspect the reported repairs. Window durations vary
  and overlapping windows are not independent. PIP counts zero successive
  differences; quantization and interpolation can affect it.
- Wrist reorientation is not whole-body sleeping position. Movement-free periods
  are not necessarily sleep. The pipeline does not diagnose disorders or classify
  sleep stages.
- Device battery/storage use and coexistence with native sleep tracking need
  device-specific evaluation. No raw ECG or PPG waveform is recorded by this app.

## Development and versions

```sh
python -m unittest discover -s offline_processing -p "test_*.py" -v
```

GitHub Actions runs the Python suite and checks that published notebooks contain
no executed outputs. Python checks do not replace simulator or physical-watch
validation. See [contributing](CONTRIBUTING.md), the [changelog](CHANGELOG.md),
and the [Night Explorer roadmap](docs/ROADMAP.md).

Repository release **v0.1.0** is the first public source snapshot and includes
recorder firmware **v1.1.1**. Earlier local development is not reconstructed as
Git history. Subsequent changes will be tracked through commits, issues, and releases.

## Research context

The movement and cardiac-response workflow draws on:

Sicbaldi et al., *Mapping the physiological landscape of body movements during
nocturnal sleep and wakefulness and their cardiovascular correlates with a wearable
multi-sensor array*, Scientific Reports.
[Read the paper](https://doi.org/10.1038/s41598-025-29723-7).

This single-wrist implementation includes adaptations and requires its own validation.
Heart-rate fragmentation is informed by
[Costa et al. (2017)](https://doi.org/10.3389/fphys.2017.00255).

Created by [Marcello Sicbaldi](https://github.com/marcellosicbaldi).
