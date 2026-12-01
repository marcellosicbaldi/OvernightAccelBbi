"""Plotting for respiration.ipynb; processing and fusion rules live in ppg_respiration."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ppg_respiration import COLORS, METHODS, RespirationConfig, fuse_respiration, prepare_measurement_ppg


def representative_window(result, window_id=None):
    windows = result["windows"]
    if windows.empty:
        return None
    ranking = windows.groupby("window_id").agg(n_included=("included", "sum"),
                                               bad_fraction=("bad_fraction", "max"),
                                               start=("start", "first"))
    if window_id is None:
        # No selection on inter-method agreement or particular respiratory rate.
        window_id = ranking.sort_values(["n_included", "bad_fraction", "start"],
                                        ascending=[False, True, True]).index[0]
    selected = windows.loc[windows.window_id == window_id]
    if selected.empty:
        raise ValueError("Unknown representative window ID")
    return selected


def plot_recording(detection, result, raw_ppg, fusion=None):
    """Filtered PPG with fiducials/bursts, method rates, and the final fused rate.

    Reconstruct the analysis waveform within each detected quiet period so
    the fiducials sit on the exact PPG used to measure them. A whole-recording
    filtered trace supplies movement/unanalyzed context outside those periods.
    Rate lines join successive windows within a run, breaking at exclusions.
    Pass fuse_respiration(result, ...) to display custom fusion thresholds;
    otherwise use that function's defaults. No accelerometer panel is drawn.
    """
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(15, 8))
    for i, burst in enumerate(detection["bursts"].itertuples()):
        axes[0].axvspan(burst.start, burst.end, color="tab:red", alpha=.3,
                       label="Movement bursts" if i == 0 else "_nolegend_")

    config = RespirationConfig(**result["config"])
    context = prepare_measurement_ppg(raw_ppg, config)
    features = result["features"]
    if not features.empty:
        for quiet_id in features.quiet_period_id.unique():
            period = result["periods"].loc[quiet_id]
            raw_period = raw_ppg.loc[(raw_ppg.index >= period.start) & (raw_ppg.index < period.end)]
            waveform = prepare_measurement_ppg(raw_period, config)
            # NumPy datetimes avoid per-sample Python datetime conversion for
            # the full-rate overnight trace; timezone-aware inputs map to UTC.
            axes[0].plot(waveform.index.to_numpy(dtype="datetime64[ns]"), waveform, color=".35", lw=.5)
            context.loc[(context.index >= period.start) & (context.index < period.end)] = np.nan
        axes[0].scatter(features.foot_time, features.raw_foot, marker="v", s=9,
                        color="tab:orange", alpha=.7, zorder=3, label="Onsets")
        axes[0].scatter(features.pwa_time, features.raw_peak, marker="^", s=9,
                        color="tab:blue", alpha=.7, zorder=3, label="Peaks")
    axes[0].plot(context.index.to_numpy(dtype="datetime64[ns]"), context, color=".35", lw=.5,
                 label=f"PPG ({config.raw_highpass_hz:g}–{config.raw_lowpass_hz:g} Hz)")

    for method in METHODS:
        part = result["windows"].loc[result["windows"].method == method].sort_values("start")
        label = method
        for _, run in part.groupby(["quiet_period_id", "signal_run_id"], sort=False):
            axes[1].plot(run.start + (run.end - run.start) / 2,
                         run.rate_bpm.where(run.included), "o-", ms=3, lw=.8,
                         alpha=.75, color=COLORS[method], label=label)
            label = "_nolegend_"
    fusion = fuse_respiration(result) if fusion is None else fusion
    for _, run in fusion.sort_values("start").groupby(["quiet_period_id", "signal_run_id"], sort=False):
        axes[2].plot(run.start + (run.end - run.start) / 2,
                     run.rate_bpm.where(run.included), "o-", ms=3, lw=.9, color=".15")
    axes[0].set(ylabel="Filtered PPG (optical units)",
                title=f"{config.raw_highpass_hz:g}–{config.raw_lowpass_hz:g} Hz PPG; onsets, peaks and movement bursts; sleep unverified")
    axes[0].legend(ncol=4, fontsize=9, loc="upper right")
    axes[1].set(ylabel="Estimated breaths/min",
                title=f"Quality-screened RIIV, RIAV and RIFV: {config.estimator}, {config.max_window_s:g} s windows; lines within quiet runs")
    if axes[1].lines:
        axes[1].legend(ncol=3, loc="upper right")
    axes[2].set(ylabel="Fused breaths/min", xlabel="Polar sensor clock (declared UTC)",
                title="Final respiratory rate: three-method agreement, RIAV/RIFV pair, then sample SD")
    if not fusion.included.any():
        axes[2].text(.5, .5, "No windows passed fusion", ha="center", transform=axes[2].transAxes)
    fig.tight_layout()
    return fig


def plot_example(raw_ppg, result, selected=None):
    fig, axes = plt.subplots(4, 1, figsize=(14, 11))
    if selected is None:
        selected = representative_window(result)
    if selected is None:
        axes[0].text(.5, .5, "No complete quiet window available", ha="center", transform=axes[0].transAxes)
        fig.tight_layout()
        return fig
    row = selected.iloc[0]
    preview_end = min(row.start + pd.Timedelta(seconds=30), row.end)
    preview_s = (preview_end - row.start).total_seconds()
    estimator = result["config"].get("estimator", "fft")
    period = result["periods"].loc[row.quiet_period_id]
    raw_period = raw_ppg.loc[(raw_ppg.index >= period.start) & (raw_ppg.index < period.end)]
    measurement = prepare_measurement_ppg(raw_period, RespirationConfig(**result["config"]))
    preview = measurement.loc[row.start:preview_end]
    features = result["features"]
    points = features.loc[(features.quiet_period_id == row.quiet_period_id)
                          & (features.foot_time >= row.start) & (features.pwa_time < preview_end)]
    axes[0].plot((preview.index - row.start).total_seconds(), preview, color=".4", lw=.7,
                 label=f"Measurement PPG ({result['config']['raw_highpass_hz']:g}–{result['config']['raw_lowpass_hz']:g} Hz)")
    for value, time, marker in (("raw_peak", "pwa_time", "^"), ("raw_foot", "foot_time", "v")):
        axes[0].scatter((points[time] - row.start).dt.total_seconds(), points[value], marker=marker, s=20,
                         label="Measured " + value.removeprefix("raw_"))
    axes[0].plot((points.riiv_time - row.start).dt.total_seconds(), points.raw_baseline,
                 "o-", ms=2, label="RIIV XB1 centres (before normalization)")
    axes[0].set(title=f"Window {row.window_id}, quiet period {row.quiet_period_id}: {row.start:%Y-%m-%d %H:%M:%S} — measurement PPG, {preview_s:g} s detail",
                ylabel="Filtered PPG (optical units)", xlabel="Seconds from window start")
    axes[0].legend(ncol=4, fontsize=9)
    data = result["signals"]
    window = data.loc[(data.signal_run_id == row.signal_run_id) & (data.time >= row.start) & (data.time < row.end)]
    for method in result.get("methods", METHODS):
        seconds = (window.time - row.start).dt.total_seconds()
        for ax, suffix in ((axes[1], "_raw"), (axes[2], "_resp")):
            values = window[method + suffix]
            sd = values.std(ddof=0)
            if sd > 0:
                ax.plot(seconds, (values - values.mean()) / sd, color=COLORS[method], lw=.9, label=method)
        metrics = selected.loc[selected.method == method].iloc[0]
        if estimator == "fft":
            spectrum = result["spectra"].loc[(result["spectra"].window_id == row.window_id)
                                             & (result["spectra"].method == method)]
            label = f"{method}: {metrics.candidate_rate_bpm:.2f}/min" + ("" if metrics.included else " (QC rejected)")
            if not spectrum.empty:
                axes[3].plot(spectrum.frequency_hz * 60, spectrum.power / spectrum.power.sum(),
                             color=COLORS[method], label=label)
        else:
            cycles = result["cycles"].loc[(result["cycles"].window_id == row.window_id)
                                          & (result["cycles"].method == method)]
            times = cycles.start + (cycles.end - cycles.start) / 2 if not cycles.empty else pd.Series(dtype="datetime64[ns, UTC]")
            label = f"{method}: {metrics.candidate_rate_bpm:.2f}/min, {len(cycles)} cycles" + ("" if metrics.included else " (QC rejected)")
            seconds = (times - row.start).dt.total_seconds()
            axes[3].plot(seconds, 60 / cycles.duration_s.astype(float), "o", ms=3,
                         color=COLORS[method], label=label)
            if np.isfinite(metrics.candidate_rate_bpm):
                axes[3].axhline(metrics.candidate_rate_bpm, ls="--", lw=.7, color=COLORS[method])
    axes[1].set(title="Pulse-centre intensity (RIIV / XB1), pulse amplitude (RIAV), and pulse period (RIFV); separately standardized",
                ylabel="Unfiltered (z)", xlabel="Seconds within window")
    low, high = np.asarray(result["config"]["respiratory_band_hz"]) * 60
    axes[2].set(title=f"{low:g}–{high:g} breaths/min bandpass, zero phase; these filtered signals feed {estimator}",
                ylabel="Respiratory surrogate (z)", xlabel="Seconds within window")
    axes[1].legend(ncol=3)
    if estimator == "fft":
        axes[3].set(title=(f"Filtered-window Hann spectra: FFT grid ≤{result['config']['fft_grid_spacing_bpm']:g}/min; "
                           f"{row.duration_s:g} s data give {60 / row.duration_s:g}/min unpadded spacing"), xlim=(low, high),
                    xlabel="Frequency (breaths/min)", ylabel="Fraction of band power/bin")
    else:
        axes[3].set(title="Count-orig: accepted cycle rates; dashed lines = 60 / mean cycle duration",
                    xlabel="Seconds within window", ylabel="Breaths/min", xlim=(0, row.duration_s))
    if axes[3].get_legend_handles_labels()[0]:
        axes[3].legend()
    fig.tight_layout()
    return fig


def plot_waveforms(result, quiet_period_id=None, max_minutes=10):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(14, 7))
    signals = result["signals"]
    if quiet_period_id is None:
        example = representative_window(result)
        quiet_period_id = None if example is None else example.quiet_period_id.iloc[0]
    part = signals.loc[signals.quiet_period_id == quiet_period_id]
    if part.empty:
        axes[0].text(.5, .5, "No continuous respiratory signal", ha="center", transform=axes[0].transAxes)
    else:
        origin = part.time.iloc[0]
        part = part.loc[part.time <= origin + pd.Timedelta(minutes=max_minutes)]
        for ax, method in zip(axes, METHODS):
            for _, run in part.groupby("signal_run_id"):
                y = run[method + "_resp"]
                sd = y.std(ddof=0)
                if sd > 0:
                    ax.plot((run.time - origin).dt.total_seconds(), (y - y.mean()) / sd,
                            color=COLORS[method], lw=.8)
            ax.set_ylabel(method + " (z)")
        axes[0].set_title(f"Quiet period {quiet_period_id}: separate methods; gaps remain visible")
    axes[-1].set_xlabel("Seconds from selected quiet period's first clean support")
    fig.tight_layout()
    return fig


def plot_comparison(result):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    common = result["comparison"].loc[result["comparison"].all_methods_included]
    pairs = [("RIIV", "RIAV"), ("RIIV", "RIFV"), ("RIAV", "RIFV")]
    for col, (a, b) in enumerate(pairs):
        axes[0, col].scatter(common[a], common[b], s=20, alpha=.65)
        limits = np.asarray(result["config"]["respiratory_band_hz"]) * 60
        axes[0, col].plot(limits, limits, "--", color=".5", lw=.8)
        axes[0, col].set(xlabel=f"{a} breaths/min", ylabel=f"{b} breaths/min", title=f"Common windows: n={len(common)}")
        axes[1, col].scatter((common[a] + common[b]) / 2, common[b] - common[a], s=20, alpha=.65)
        axes[1, col].axhline(0, color=".5", lw=.8)
        axes[1, col].set(xlabel="Mean estimated breaths/min", ylabel=f"{b} − {a} breaths/min")
    fig.suptitle("Matched windows passing all configured methods; descriptive agreement, no reference accuracy or independent-window inference")
    fig.tight_layout()
    return fig
