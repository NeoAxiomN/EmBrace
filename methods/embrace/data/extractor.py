# methods/embrace/data/extractor.py

import numpy as np
from scipy.signal import welch


ZCR_VERSIONS = ("v1", "v2")


def extract_eeg_meta_feature(data, fs, *, zcr_version="v2"):
    """
    Extracts meta-features from EEG signals.

    Parameters:
    - data: np.ndarray, shape (num_channels, patch_num, patch_size)
    - fs: int, sampling frequency of the EEG signals

    Returns:
    - meta_features: np.ndarray, shape (num_channels, 10)
    """
    data = np.asarray(data)
    if zcr_version not in ZCR_VERSIONS:
        raise ValueError(f"unsupported zcr_version {zcr_version!r}, expected one of {ZCR_VERSIONS}")
    if not isinstance(fs, int) or fs <= 0:
        raise ValueError("fs must be a positive integer sampling rate")
    if data.ndim not in (2, 3) or any(size == 0 for size in data.shape) or data.shape[-1] < 2:
        raise ValueError("expected EEG [channels, time] or [channels, patches, patch_size] with patch_size >= 2")
    if not np.isfinite(data).all():
        raise ValueError("EEG contains non-finite values")

    if data.ndim == 3:
        channel_num, patch_num, patch_size = data.shape
        data = data.reshape(channel_num, patch_num * patch_size)
    else:
        patch_size = fs
        patch_num = data.shape[1] // patch_size
        if data.shape[1] != patch_num * patch_size:
            raise ValueError("EEG time dimension must be a multiple of fs")

    channel_num = data.shape[0]
    bands = {'delta': [0.5, 4], 'theta': [4, 8], 'alpha': [8, 13], 'beta': [13, 30], 'gamma': [30, 45]}
    meta_features = np.zeros((channel_num, 10))

    for c in range(channel_num):
        signal_slice = data[c, :]
        mean_val = np.mean(signal_slice)
        std_val = np.std(signal_slice)

        if zcr_version == "v1":
            zero_crossing_rate = ((signal_slice[:-1] * signal_slice[1:]) < 0).sum() / patch_size
        else:
            centered_signal = signal_slice - mean_val
            zero_crossing_rate = np.count_nonzero(np.diff(np.sign(centered_signal))) / (len(centered_signal) - 1)

        freqs, psd = welch(signal_slice, fs, nperseg=patch_size)
        band_powers = []
        for band_name, freq_range in bands.items():
            min_freq, max_freq = freq_range
            idx_band = np.logical_and(freqs >= min_freq, freqs <= max_freq)
            band_power = np.sum(psd[idx_band])
            band_powers.append(band_power)
        band_powers_db = 10 * np.log10(np.array(band_powers) + 1e-10)

        alpha_power = band_powers[2]
        beta_power = band_powers[3]
        theta_power = band_powers[1]
        alpha_beta_ratio = alpha_power / beta_power if beta_power > 0 else 0
        theta_alpha_ratio = theta_power / alpha_power if theta_power > 0 and alpha_power > 0 else 0

        meta_features[c, :] = np.array([
            mean_val, std_val, zero_crossing_rate, band_powers_db[0], band_powers_db[1],
            band_powers_db[2], band_powers_db[3], band_powers_db[4], alpha_beta_ratio, theta_alpha_ratio,
        ])

    return meta_features
