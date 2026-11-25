# data/datasets/dataset_chb.py

import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset


class CHBDataset(Dataset):
    def __init__(self, data_dir, mode="train", scale=None):
        self.scale = scale
        mode_dir = os.path.join(data_dir, mode)
        self.files = [os.path.join(mode_dir, file_name) for file_name in os.listdir(mode_dir)]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with open(self.files[idx], "rb") as file:
            data_dict = pickle.load(file)

        data = data_dict["X"]

        if self.scale:
            data = data * self.scale

        return data, data_dict["y"]

    @staticmethod
    def collate_fn(batch):
        data, labels = zip(*batch)
        return (torch.from_numpy(np.array(data)).float().contiguous(), torch.from_numpy(np.array(labels)).long())


def prepare_datasets_chb(data_dir, scale=None):
    return {
        "train": CHBDataset(data_dir=data_dir, mode="train", scale=scale),
        "val": CHBDataset(data_dir=data_dir, mode="val", scale=scale),
        "test": CHBDataset(data_dir=data_dir, mode="test", scale=scale),
    }
