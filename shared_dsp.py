"""
shared_dsp.py — Single source of truth for feature extraction.

Both virtualkeyboard.py and train_and_export_model.py import from here,
eliminating the duplicated features() function.
"""

import numpy as np
import dsp_lite

# DSP parameters (matched to Edge Impulse v4 defaults used during training)
_DSP_PARAMS = dict(
    implementation_version=4,
    draw_graphs=False,
    axes=["TP9", "AF7", "AF8", "TP10"],
    sampling_freq=256,          # Muse 2 native rate
    scale_axes=1,
    input_decimation_ratio=1,
    filter_type="none",
    filter_cutoff=0,
    filter_order=0,
    analysis_type="FFT",
    fft_length=64,
    spectral_peaks_count=0,
    spectral_peaks_threshold=0,
    spectral_power_edges="0",
    do_log=True,
    do_fft_overlap=True,
    wavelet_level=2,
    wavelet="rbio3.1",
    extra_low_freq=False,
)

NUM_FEATURES = 65


def features(raw_data):
    """Extract 65 spectral features from a flattened EEG window.

    Parameters
    ----------
    raw_data : array-like
        Flattened 1-D array of shape (samples * channels,).
        For a 512-sample, 4-channel window this is 2048 values
        in sample-major order.

    Returns
    -------
    list[float]
        Feature vector (length >= 65; callers should slice [:65]).
    """
    raw_data = np.asarray(raw_data, dtype=np.float32)
    output = dsp_lite.generate_features(raw_data=raw_data, **_DSP_PARAMS)
    return output["features"]
