# methods/embrace/preprocess.py

import argparse
from pathlib import Path
import pickle
import shutil

import lmdb
import numpy as np
from tqdm import tqdm

from methods.embrace.data.extractor import ZCR_VERSIONS, extract_eeg_meta_feature


def _generate_lmdb_features(data_path, output_path, fs, zcr_version):
    with lmdb.open(str(data_path), readonly=True, lock=False, readahead=True, meminit=False) as source:
        with source.begin() as raw:
            index = raw.get(b"__keys__")
            if index is None:
                raise KeyError("EEG LMDB has no __keys__ split index")

            splits = pickle.loads(index)
            keys = dict.fromkeys(key for split in ("train", "val", "test") for key in splits[split])

            with lmdb.open(str(output_path), map_size=1 << 40) as destination:
                with destination.begin(write=True) as meta:
                    for key in tqdm(keys, desc="EmBrace meta features", mininterval=10):
                        value = raw.get(key.encode())
                        if value is None:
                            raise KeyError(f"EEG sample is missing for LMDB key {key!r}")

                        sample = pickle.loads(value)["sample"]
                        features = extract_eeg_meta_feature(sample, fs, zcr_version=zcr_version)
                        meta.put(key.encode(), pickle.dumps(features))

                    meta.put(b"__keys__", index)


def _generate_isruc_features(source, output, fs, zcr_version):
    paths = sorted((source / "seq").glob("*/*.npy"))
    if not paths:
        raise FileNotFoundError(f"no ISRUC sequences found under {source / 'seq'}")

    for path in tqdm(paths, desc="ISRUC meta features", mininterval=10):
        sequence = np.load(path, allow_pickle=False)
        # Keep the original per-epoch Welch window (one full epoch, not one second).
        features = np.stack([extract_eeg_meta_feature(epoch[:, None, :], fs, zcr_version=zcr_version)
            for epoch in sequence])

        target = output / path.relative_to(source / "seq")
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, features.astype(np.float32))


def _generate_pickle_features(source, output, fs, data_format, zcr_version):
    paths = sorted(source.glob("sub*.pkl") if data_format == "attention" else source.glob("*/*.pkl"))
    if not paths:
        raise FileNotFoundError(f"no {data_format} samples found under {source}")

    for path in tqdm(paths, desc=f"{data_format} meta features", mininterval=10):
        with path.open("rb") as file:
            payload = pickle.load(file)

        if data_format == "attention":
            features = [
                np.stack([extract_eeg_meta_feature(segment, fs, zcr_version=zcr_version) for segment in trial])
                for trial in payload["data"]
            ]
        else:
            features = extract_eeg_meta_feature(payload["X"], fs, zcr_version=zcr_version)

        target = output / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as file:
            pickle.dump({"meta_feature": features}, file)


def _generate_tuev_features(source, output, fs, zcr_version):
    split_dirs = ("processed_train", "processed_eval", "processed_test")

    for split in split_dirs:
        paths = sorted((source / split).glob("*.pkl"))
        if not paths:
            raise FileNotFoundError(f"no TUEV samples found under {source / split}")

        for path in tqdm(paths, desc=f"TUEV {split} meta features", mininterval=10):
            with path.open("rb") as stream:
                payload = pickle.load(stream)

            signal = np.asarray(payload["signal"]).reshape(16, 5, 200)
            features = extract_eeg_meta_feature(signal, fs, zcr_version=zcr_version)

            target = output / split / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as stream:
                pickle.dump({"meta_feature": features.astype(np.float32)}, stream)


def generate_meta_features(data_path, output_path=None, *, data_format="lmdb", fs=200, zcr_version="v2"):
    source = Path(data_path).expanduser().resolve()
    if zcr_version not in ZCR_VERSIONS:
        raise ValueError(f"unsupported zcr_version {zcr_version!r}, expected one of {ZCR_VERSIONS}")

    directory = "embrace_meta_features" if zcr_version == "v1" else "embrace_meta_features_v2"
    output = Path(output_path).expanduser().resolve() if output_path else source / directory

    if data_format not in {"lmdb", "isruc", "attention", "chb-mit", "tuev"}:
        raise ValueError(f"unsupported EEG storage format: {data_format!r}")
    if not isinstance(fs, int) or fs <= 0:
        raise ValueError("fs must be a positive integer sampling rate")
    if not source.is_dir():
        raise FileNotFoundError(f"EEG directory does not exist: {source}")
    if output == source or output in source.parents:
        raise ValueError("meta-feature output must be separate from the EEG directory")

    output.mkdir(parents=True, exist_ok=False)

    try:
        if data_format == "lmdb":
            _generate_lmdb_features(source, output, fs, zcr_version)
        elif data_format == "isruc":
            _generate_isruc_features(source, output, fs, zcr_version)
        elif data_format == "tuev":
            _generate_tuev_features(source, output, fs, zcr_version)
        else:
            _generate_pickle_features(source, output, fs, data_format, zcr_version)
    except Exception:
        shutil.rmtree(output)
        raise

    return output


def main():
    parser = argparse.ArgumentParser(
        description="Generate EmBrace meta features from existing EEG data without modifying it."
    )
    parser.add_argument("--data-path", required=True, help="preprocessed EEG directory")
    parser.add_argument("--output-path", help="output directory; defaults to <data-path>/embrace_meta_features_v2 "
        "(v2) or <data-path>/embrace_meta_features (v1)")
    parser.add_argument("--format", dest="data_format", choices=("lmdb", "isruc", "attention", "chb-mit", "tuev"),
        default="lmdb", help="EEG storage format (default: lmdb)")
    parser.add_argument("--fs", type=int, default=200, help="sampling rate in Hz (default: 200)")
    parser.add_argument("--zcr-version", choices=ZCR_VERSIONS, default="v2",
        help="Use v2 (default) for centered sign changes or v1 for raw patch-normalized crossings.")

    args = parser.parse_args()
    output = generate_meta_features(
        args.data_path, args.output_path, data_format=args.data_format, fs=args.fs, zcr_version=args.zcr_version,
    )

    print(f"EmBrace meta features saved to: {output}")


if __name__ == "__main__":
    main()
