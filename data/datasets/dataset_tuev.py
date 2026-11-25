# data/datasets/dataset_tuev.py

import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset


class TUEVDataset(Dataset):
    def __init__(self, data_dir, files, scale=None):
        self.data_dir = data_dir
        self.files = tuple(sorted(files))
        self.scale = scale

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = os.path.join(self.data_dir, self.files[idx])

        with open(file_path, "rb") as file:
            data_dict = pickle.load(file)

        data = np.asarray(data_dict["signal"], dtype=np.float32).reshape(16, 5, 200) / 100.0

        if self.scale:
            data = data * self.scale

        label = int(np.asarray(data_dict["label"]).reshape(-1)[0]) - 1

        return data, label

    @staticmethod
    def collate_fn(batch):
        data, labels = zip(*batch)
        return (
            torch.from_numpy(np.array(data, dtype=np.float32)).float(),
            torch.from_numpy(np.array(labels, dtype=np.int64)).long(),
        )


def prepare_datasets_tuev(data_dir, scale=None):
    split_to_dir = {"train": "processed_train", "val": "processed_eval", "test": "processed_test"}
    return {
        split: TUEVDataset(
            data_dir=os.path.join(data_dir, directory_name),
            files=os.listdir(os.path.join(data_dir, directory_name)), scale=scale,
        )
        for split, directory_name in split_to_dir.items()
    }
