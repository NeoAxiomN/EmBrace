# methods/embrace/data/datasets.py

import pickle
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from data.datasets import create_datasets
from data.storage.lmdb.cache import LmdbResourceCache
from data.storage.lmdb.dataset import LmdbDataset


def close_datasets(datasets):
    for dataset in datasets.values():
        close = getattr(dataset, "close", None)
        if callable(close):
            close()


def load_meta_features(path: str | Path, *, key: str | None = None) -> Any:
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"meta feature file does not exist: {source}")

    suffix = source.suffix.lower()
    if suffix in {".pt", ".pth"}:
        return torch.load(source, map_location="cpu", weights_only=False)

    if suffix == ".npy":
        return np.load(source, allow_pickle=False)

    if suffix == ".npz":
        payload = np.load(source, allow_pickle=False)
        if key is None:
            keys = list(payload.files)
            if len(keys) != 1:
                raise ValueError(f"meta archive {source} contains multiple arrays; choose one with key=...")
            key = keys[0]

        if key not in payload:
            raise KeyError(f"meta archive {source} has no array named {key!r}")
        return payload[key]

    raise ValueError(f"unsupported meta feature format: {source.suffix!r}")


class MetaFeatureDataset(Dataset):
    def __init__(self, dataset: Dataset, meta_features: Any, *, feature_dim: int | None = 10):
        self.dataset = dataset
        self.meta_features = meta_features
        self.base_collate_fn = getattr(dataset, "collate_fn", None)

        if len(dataset) != len(meta_features):
            raise ValueError(
                f"meta feature count must match dataset length: dataset={len(dataset)}, meta={len(meta_features)}")

        if feature_dim is not None:
            sample = self._as_tensor(meta_features[0])
            if sample.ndim < 2 or sample.shape[-1] != feature_dim:
                raise ValueError(
                    f"expected meta samples with trailing dimension {feature_dim}, got shape {tuple(sample.shape)}")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        item = self.dataset[index]
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("wrapped dataset items must have the form (inputs, labels)")

        inputs, labels = item
        return inputs, labels, self._as_tensor(self.meta_features[index])

    @staticmethod
    def _as_tensor(value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.detach().clone().float()
        return torch.as_tensor(value, dtype=torch.float32)

    def collate_fn(self, batch: Sequence[tuple[Any, Any, Any]]):
        inputs_labels = [(item[0], item[1]) for item in batch]
        if self.base_collate_fn is None:
            inputs, labels = torch.utils.data.default_collate(inputs_labels)
        else:
            inputs, labels = self.base_collate_fn(inputs_labels)

        meta = torch.stack([self._as_tensor(item[2]) for item in batch], dim=0)
        return inputs, labels, meta

    def close(self):
        close = getattr(self.dataset, "close", None)
        if callable(close):
            close()


class LmdbMetaFeatureDataset(LmdbDataset):
    def __init__(self, data_dir, *, mode="train", scale=None, label_dtype="long",
            flatten_labels=False, meta_dir=None):
        super().__init__(Path(data_dir).expanduser(), mode=mode, scale=scale,
            label_dtype=label_dtype, flatten_labels=flatten_labels)

        self.meta_dir = (str(Path(meta_dir).expanduser()) if meta_dir
            else str(Path(self.data_dir) / "embrace_meta_features_v2"))
        self.db_meta = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state.update(db_data=None, db_meta=None)
        return state

    def _init_db(self):
        super()._init_db()

        if self.db_meta is None:
            try:
                self.db_meta = LmdbResourceCache.get_env(self.meta_dir)
            except Exception as error:
                raise FileNotFoundError(
                    f"meta feature LMDB does not exist or cannot be opened: {self.meta_dir}") from error

    def close(self):
        super().close()

        if self.db_meta is not None:
            LmdbResourceCache.close_env(self.meta_dir)
            self.db_meta = None

    def __getitem__(self, index):
        inputs, labels = super().__getitem__(index)

        with self.db_meta.begin() as transaction:
            raw_meta = transaction.get(self.keys[index].encode())
        if raw_meta is None:
            raise KeyError(f"meta feature is missing for LMDB sample key {self.keys[index]!r}")

        return inputs, labels, pickle.loads(raw_meta)

    def collate_fn(self, batch):
        samples, labels, metas = zip(*batch)
        inputs, labels = super().collate_fn(list(zip(samples, labels)))
        return inputs, labels, torch.from_numpy(np.asarray(metas)).float()


class TUEVMetaFeatureDataset(Dataset):
    def __init__(self, dataset: Dataset, meta_dir: str | Path):
        self.dataset = dataset
        self.meta_dir = Path(meta_dir).expanduser()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        inputs, labels = self.dataset[index]
        sample_path = Path(self.dataset.data_dir) / self.dataset.files[index]
        meta_path = self.meta_dir / sample_path.parent.name / sample_path.name
        if not meta_path.is_file():
            raise FileNotFoundError(f"TUEV EmBrace meta feature is missing: {meta_path}")
        with meta_path.open("rb") as stream:
            features = pickle.load(stream)["meta_feature"]
        return inputs, labels, features

    def collate_fn(self, batch):
        samples, labels, metas = zip(*batch)
        inputs, labels = self.dataset.collate_fn(list(zip(samples, labels)))
        return inputs, labels, torch.from_numpy(np.asarray(metas)).float()

    def close(self):
        close = getattr(self.dataset, "close", None)
        if callable(close):
            close()


def prepare_lmdb_meta_datasets(data_dir: str | Path, *, scale: float | None = None, label_dtype: str = "long",
        flatten_labels: bool = False, meta_dir: str | Path | None = None) -> dict[str, LmdbMetaFeatureDataset]:
    return {split: LmdbMetaFeatureDataset(data_dir, mode=split, scale=scale, label_dtype=label_dtype,
        flatten_labels=flatten_labels, meta_dir=meta_dir) for split in ("train", "val", "test")}


def attach_meta_features(datasets: Mapping[str, Dataset], meta_by_split: Mapping[str, Any],
        *, feature_dim: int | None = 10) -> dict[str, MetaFeatureDataset]:
    missing = sorted(set(datasets).difference(meta_by_split))
    if missing:
        raise KeyError(f"meta features are missing for dataset splits: {missing}")

    return {split: MetaFeatureDataset(dataset, meta_by_split[split], feature_dim=feature_dim)
        for split, dataset in datasets.items()}


LMDB_META_DATASETS = frozenset({"bciciv2a", "faced", "hmc", "mumtaz", "physio", "seedv", "shu", "speech", "stress"})


def create_datasets_for_embrace(dataset, data_dir, scale=None, *, using_meta_features=True, meta_dir=None):
    if not using_meta_features:
        return create_datasets(dataset=dataset, data_dir=data_dir, scale=scale)
    if dataset == "tuev":
        datasets = create_datasets(dataset=dataset, data_dir=data_dir, scale=scale)
        feature_dir = meta_dir or Path(data_dir) / "embrace_meta_features_v2"
        return {split: TUEVMetaFeatureDataset(current, feature_dir) for split, current in datasets.items()}
    if dataset not in LMDB_META_DATASETS:
        raise ValueError(f"dataset {dataset!r} has no EmBrace LMDB meta-feature adapter")

    return prepare_lmdb_meta_datasets(data_dir=data_dir, scale=scale, meta_dir=meta_dir)
