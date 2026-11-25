# data/datasets/dataset_attention.py

import os.path as path
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset


def load_data_per_subject(load_path, subject):
    subject_path = path.join(load_path, f"sub{subject}.pkl")

    with open(subject_path, "rb") as file:
        dataset = pickle.load(file)

    return dataset["data"], dataset["label"]


def load_data(load_path, load_indices, concat=True):
    data = []
    labels = []

    for subject in load_indices:
        subject_data, subject_labels = load_data_per_subject(load_path, subject)
        data.extend(subject_data)
        labels.extend(subject_labels)

    if concat:
        data = np.concatenate(data)
        labels = np.concatenate(labels)

    return data, labels


def normalize(train, val, test):
    mean = np.mean(train, axis=(0, 2, 3), keepdims=True)
    standard_deviation = np.std(train, axis=(0, 2, 3), keepdims=True)
    standard_deviation[standard_deviation == 0] = 1e-6

    return ((train - mean) / standard_deviation, (val - mean) / standard_deviation, (test - mean) / standard_deviation)


class AttentionDataset(Dataset):
    def __init__(self, data_dir, mode="train", scale=None):
        self.data_dir = data_dir
        self.scale = scale

        if mode == "train":
            load_indices = range(0, 16)
        elif mode == "val":
            load_indices = range(16, 21)
        elif mode == "test":
            load_indices = range(21, 26)
        else:
            raise ValueError(f"unsupported dataset mode: {mode!r}")

        self.data, self.label = load_data(load_path=self.data_dir, load_indices=load_indices, concat=True)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        data = self.data[idx]

        if self.scale:
            data = data * self.scale

        return data, self.label[idx]

    @staticmethod
    def collate_fn(batch):
        data, labels = zip(*batch)
        return (torch.from_numpy(np.array(data)).float(), torch.from_numpy(np.array(labels)).long())


def prepare_datasets_attention(data_dir, scale=None):
    datasets = {
        "train": AttentionDataset(data_dir=data_dir, mode="train", scale=scale),
        "val": AttentionDataset(data_dir=data_dir, mode="val", scale=scale),
        "test": AttentionDataset(data_dir=data_dir, mode="test", scale=scale),
    }

    train_data, val_data, test_data = normalize(datasets["train"].data, datasets["val"].data, datasets["test"].data)
    datasets["train"].data = train_data
    datasets["val"].data = val_data
    datasets["test"].data = test_data

    return datasets
