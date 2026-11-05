from scipy.signal import welch
import numpy as np
import os
import lmdb
import pickle
from tqdm import tqdm


def extract_eeg_meta_feature(data, fs):
    """
    Extracts meta-features from EEG signals.

    Parameters:
    - data: np.ndarray, shape (num_channels, patch_num, patch_size)
    - fs: int, sampling frequency of the EEG signals

    Returns:
    - meta_features: np.ndarray, shape (num_channels, 10)
    """
    if len(data.shape) == 3:
        channel_num, patch_num, patch_size = data.shape
        data = data.reshape(channel_num, patch_num * patch_size)
    else:
        patch_size = fs
        patch_num = data.shape[1] // patch_size
        assert data.shape[1] == patch_num * patch_size, "data length is not correct"

    channel_num = data.shape[0]

    bands = {'delta': [0.5, 4], 'theta': [4, 8], 'alpha': [8, 13], 'beta': [13, 30], 'gamma': [30, 45]}

    meta_features = np.zeros((channel_num, 10))

    for c in range(channel_num):
        signal_slice = data[c, :]

        mean_val = np.mean(signal_slice)
        std_val = np.std(signal_slice)

        centered_signal = signal_slice - np.mean(signal_slice)
        zero_crossings = np.where(np.diff(np.sign(centered_signal)))[0]
        zero_crossing_rate = len(zero_crossings) / (len(centered_signal) - 1)
        # zero_crossing_rate = ((signal_slice[:-1] * signal_slice[1:]) < 0).sum() / patch_size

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

        meta_features[c, :] = np.array(
            [
                mean_val,
                std_val,
                zero_crossing_rate,
                band_powers_db[0],
                band_powers_db[1],
                band_powers_db[2],
                band_powers_db[3],
                band_powers_db[4],
                alpha_beta_ratio,
                theta_alpha_ratio,
            ]
        )

    return meta_features


def generate_meta_features_from_prepocessed_db(data_path, output_path):
    print(f"Opening existing data database at: {data_path}")
    db = lmdb.open(data_path, readonly=True, lock=False, readahead=True, meminit=False)

    with db.begin(write=False) as txn:
        keys_data = txn.get('__keys__'.encode())
        if keys_data is None:
            print("[ERROR] '__keys__' not found in the database. Please check your data processing script.")
            return

        keys = pickle.loads(keys_data)

    all_keys = []

    for mode in ['train', 'val', 'test']:
        all_keys.extend(keys[mode])

    print(f"Found a total of {len(all_keys)} samples to process.")
    print(f"Creating new meta-feature database at: {output_path}")
    db_meta_features = lmdb.open(output_path, map_size=1099511627776)

    with db_meta_features.begin(write=True) as txn_meta:
        with db.begin(write=False) as txn_raw:
            for key in tqdm(all_keys, desc="Extracting and saving meta-features", mininterval=10):
                raw_data_value = txn_raw.get(key.encode())
                if raw_data_value:
                    raw_data_dict = pickle.loads(raw_data_value)
                    sample_data = raw_data_dict['sample']

                    meta_feature = extract_eeg_meta_feature(sample_data, fs=200)

                    txn_meta.put(key.encode(), pickle.dumps(meta_feature))
                else:
                    print(f"[WARNING] Key {key} not found in the raw data database. Skipping.")

    db.close()
    db_meta_features.close()
    print("\nMeta-feature database successfully created.")


if __name__ == "__main__":
    # Shape: (62 channels, 1 seconds, 200 timesteps)
    dummy_eeg_data = np.random.randn(62, 1, 200)
    eeg_meta_features = extract_eeg_meta_feature(dummy_eeg_data, fs=200)
    print(eeg_meta_features.shape)
