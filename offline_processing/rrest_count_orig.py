# SPDX-License-Identifier: GPL-3.0-or-later
"""Count-orig respiratory-cycle estimation, adapted from RRest v2.0 CtO.m.

Original RRest: Copyright (C) 2016 King's College London; Peter H. Charlton.
Reference: https://github.com/peterhcharlton/RRest/blob/master/RRest_v2.0/Algorithms/estimate_rr/CtO.m
Method: Schaefer and Kratky (2008), implemented in Charlton et al. (2016),
doi:10.1088/0967-3334/37/4/610. Distributed under GPL-3.0-or-later; see
licenses/RRest-GPL-3.0.txt. No warranty of merchantability or fitness is given.

The caller supplies a finite, preprocessed respiratory modulation. As in
CtO.m, no additional window detrending, tapering, peak-distance constraint,
or cycle-duration screening is applied here. Strict neighboring-sample
comparisons exclude plateaus. MATLAB's quantile convention is reproduced
with NumPy's Hazen quantile. Empty/constant inputs are handled explicitly.
This estimator alone is not the complete RRest preprocessing/fusion pipeline.
"""
import numpy as np
import pandas as pd


def count_orig(values, fs):
    """Return metrics, all extrema, and accepted cycles on the input sample grid.

    A cycle spans consecutive retained peaks with exactly one retained negative
    trough between them. The rate is 60 / mean(cycle duration), not the mean of
    individual cycle rates. Missing estimates remain NaN with their diagnostics.
    """
    values = np.asarray(values, dtype=float)
    if (values.ndim != 1 or len(values) < 3 or not np.isfinite(values).all()
            or not np.isfinite(fs) or fs <= 0):
        raise ValueError("Count-orig needs >=3 finite samples and a positive sampling rate")
    sd = float(np.std(values))
    if sd <= np.finfo(float).eps * max(1., np.max(abs(values))) * 100:
        raise ValueError("no_modulation_variance")
    peaks = np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] > values[2:])) + 1
    troughs = np.flatnonzero((values[1:-1] < values[:-2]) & (values[1:-1] < values[2:])) + 1
    threshold = .2 * float(np.quantile(values[peaks], .75, method="hazen")) if len(peaks) else np.nan
    kept_peaks = peaks[values[peaks] > threshold]
    kept_troughs = troughs[values[troughs] < 0]
    extrema = pd.concat([
        pd.DataFrame({"sample": peaks, "value": values[peaks], "kind": "peak",
                      "retained": np.isin(peaks, kept_peaks)}),
        pd.DataFrame({"sample": troughs, "value": values[troughs], "kind": "trough",
                      "retained": np.isin(troughs, kept_troughs)}),
    ], ignore_index=True).sort_values("sample").reset_index(drop=True)
    records = []
    for left, right in zip(kept_peaks[:-1], kept_peaks[1:]):
        inside = kept_troughs[(kept_troughs > left) & (kept_troughs < right)]
        if len(inside) == 1:
            records.append({"start_sample": int(left), "end_sample": int(right),
                            "trough_sample": int(inside[0]), "duration_s": (right - left) / fs})
    cycles = pd.DataFrame(records, columns=["start_sample", "end_sample", "trough_sample", "duration_s"])
    mean_duration = float(cycles.duration_s.mean()) if len(cycles) else np.nan
    metrics = {"candidate_rate_bpm": 60 / mean_duration if len(cycles) else np.nan,
               "modulation_sd": sd, "peak_amplitude_threshold": threshold,
               "n_peaks": len(peaks), "n_troughs": len(troughs),
               "n_retained_peaks": len(kept_peaks), "n_retained_troughs": len(kept_troughs),
               "n_valid_cycles": len(cycles), "mean_cycle_duration_s": mean_duration,
               "cycle_duration_sd_s": float(cycles.duration_s.std(ddof=1)) if len(cycles) > 1 else np.nan}
    return metrics, extrema, cycles
