# data/storage/lmdb/dataset.py

import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from data.storage.lmdb.cache import LmdbResourceCache


class LmdbDataset(Dataset):
    def __init__(self, data_dir, mode="train", scale=None, label_dtype="long", flatten_labels=False):
        self.data_dir = str(data_dir)
        self.scale = scale
        self.label_dtype = label_dtype
        self.flatten_labels = flatten_labels
        self.keys = LmdbResourceCache.get_keys_by_mode(self.data_dir)[mode]
        self.db_data = None

    def _init_db(self):
        if self.db_data is None:
            self.db_data = LmdbResourceCache.get_env(self.data_dir)

    def close(self):
        if self.db_data is not None:
            LmdbResourceCache.close_env(self.data_dir)
            self.db_data = None

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        self._init_db()
        key = self.keys[idx].encode()

        with self.db_data.begin() as transaction:
            pair = pickle.loads(transaction.get(key))

        x, y = pair["sample"], pair["label"]

        if self.scale:
            x = x * self.scale

        return x, y

    def collate_fn(self, batch):
        samples, labels = zip(*batch)
        x = torch.from_numpy(np.array(samples)).float()

        y = torch.from_numpy(np.array(labels))

        if self.label_dtype == "float":
            y = y.float()
        else:
            y = y.long()

        if self.flatten_labels:
            y = y.view(-1)

        return x, y


def prepare_lmdb_datasets(data_dir, scale=None, *, label_dtype="long", flatten_labels=False):
    return {
        "train": LmdbDataset(
            data_dir=data_dir, mode="train", scale=scale,
            label_dtype=label_dtype, flatten_labels=flatten_labels,
        ),
        "val": LmdbDataset(
            data_dir=data_dir, mode="val", scale=scale,
            label_dtype=label_dtype, flatten_labels=flatten_labels,
        ),
        "test": LmdbDataset(
            data_dir=data_dir, mode="test", scale=scale,
            label_dtype=label_dtype, flatten_labels=flatten_labels,
        ),
    }
