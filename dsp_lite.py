"""
dsp_lite.py — Lean spectral-analysis DSP for the Muse BCI pipeline.

Derived from the Edge Impulse spectral analysis processing block (v4, FFT only).
Strips ~300 lines of unused code paths (v1/v2/v3, wavelet, peaks, graph-drawing,
filter-stability checks) to keep only what this project actually exercises.

Numerical output is identical to the original dsp.py for the parameter set used
by shared_dsp.features().
"""

import math
import numpy as np
from scipy.stats import skew, kurtosis as _kurtosis


# ---------------------------------------------------------------------------
#  Inlined helpers (from common/spectrum.py)
# ---------------------------------------------------------------------------

def _zero_handling(x):
    """Replace zeros with epsilon so log10 doesn't explode."""
    return np.where(x == 0, 1e-10, x)


def _welch_max_hold(fx, sampling_freq, nfft, n_overlap):
    """Max-hold Welch PSD estimate (short-time FFT, keep max per bin)."""
    n_overlap = int(n_overlap)
    spec_powers = np.zeros(nfft // 2 + 1)
    ix = 0
    while ix <= len(fx):
        segment = fx[ix:ix + nfft]          # auto-truncates if short
        fft_out = np.abs(np.fft.rfft(segment, nfft))
        np.maximum(spec_powers, fft_out ** 2 / nfft, out=spec_powers)
        ix += nfft - n_overlap
    freqs = np.fft.rfftfreq(nfft, 1.0 / sampling_freq)
    return freqs, spec_powers


# ---------------------------------------------------------------------------
#  Core feature extraction (v4 FFT path only)
# ---------------------------------------------------------------------------

def _extract_spec_features(fx, sampling_freq, fft_length, do_log, do_fft_overlap):
    """Extract spectral features for a single axis.

    Returns (features_list, spec_powers_array).
    """
    features = []

    # Time-domain stats
    features.append(np.sqrt(np.mean(np.square(fx))))   # RMS
    features.append(float(skew(fx)))                   # Skewness
    features.append(float(_kurtosis(fx)))               # Kurtosis

    # Welch max-hold PSD
    overlap = fft_length / 2 if do_fft_overlap else 0
    freqs, spec_powers = _welch_max_hold(fx, sampling_freq, fft_length, overlap)

    # v4 adds spectral skewness / kurtosis
    features.append(float(skew(spec_powers)))
    features.append(float(_kurtosis(spec_powers)))

    # Log-scale spectral bins (skip DC bin 0)
    if do_log:
        spec_powers = np.log10(_zero_handling(spec_powers))

    start_bin = 1
    stop_bin = fft_length // 2 + 1
    for i in range(start_bin, stop_bin):
        features.append(spec_powers[i])

    return features, spec_powers


def generate_features(implementation_version, draw_graphs, raw_data, axes,
                      sampling_freq, scale_axes, input_decimation_ratio,
                      filter_type, filter_cutoff, filter_order,
                      analysis_type, fft_length, spectral_peaks_count,
                      spectral_peaks_threshold, spectral_power_edges,
                      do_log, do_fft_overlap,
                      wavelet_level, wavelet, extra_low_freq):
    """Generate spectral features — v4 FFT path only.

    Signature is kept identical to the original dsp.generate_features()
    so callers don't need to change.  Unused parameters are accepted
    but ignored.
    """
    if implementation_version != 4:
        raise ValueError("dsp_lite only supports implementation_version=4")
    if not math.log2(fft_length).is_integer():
        raise ValueError("FFT length must be a power of 2")
    if len(raw_data) < 1:
        raise ValueError("Input data must not be empty")

    raw_data = raw_data.reshape(len(raw_data) // len(axes), len(axes))

    features = []
    for ax in range(len(axes)):
        fx = raw_data[:, ax].astype(np.float32) * scale_axes
        fx = fx - np.mean(fx)                               # DC removal

        f, _ = _extract_spec_features(fx, sampling_freq, fft_length,
                                      do_log, do_fft_overlap)
        features.extend(f)

    return {
        "features": np.array(features).tolist(),
        "graphs": [],
        "labels": [],
        "fft_used": [fft_length],
        "output_config": {"type": "flat", "shape": {"width": len(features)}},
    }
