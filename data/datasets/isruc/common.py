# data/datasets/isruc/common.py

import os

import numpy as np
import torch
from torch.utils.data import Dataset


class ISRUCSequenceDataset(Dataset):
    def __init__(self, data_paths, scale=None):
        self.data_paths = data_paths
        self.scale = scale

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, idx):
        sequence_path, label_path = self.data_paths[idx]
        sequence = np.load(sequence_path)

        if self.scale:
            sequence = sequence * self.scale

        return sequence, np.load(label_path)

    @staticmethod
    def collate_fn(batch):
        sequences, labels = zip(*batch)
        x = torch.from_numpy(np.array(sequences)).float().view(-1, 6, 30, 200)
        y = torch.from_numpy(np.array(labels)).long().reshape(-1)

        return x, y


def prepare_isruc_datasets(data_dir, group, subject_count, train_subject_count, validation_subject_count, scale=None):
    subject_paths = _load_subject_paths(data_dir=data_dir, group=group, subject_count=subject_count)
    train_paths = []
    validation_paths = []
    test_paths = []
    validation_start = train_subject_count
    test_start = validation_start + validation_subject_count

    for subject_index, paths in enumerate(subject_paths):
        if subject_index < validation_start:
            train_paths.extend(paths)
        elif subject_index < test_start:
            validation_paths.extend(paths)
        else:
            test_paths.extend(paths)

    return {
        "train": ISRUCSequenceDataset(data_paths=train_paths, scale=scale),
        "val": ISRUCSequenceDataset(data_paths=validation_paths, scale=scale),
        "test": ISRUCSequenceDataset(data_paths=test_paths, scale=scale),
    }


def _load_subject_paths(data_dir, group, subject_count):
    sequences_dir = os.path.join(data_dir, "seq")
    labels_dir = os.path.join(data_dir, "labels")
    subject_paths = []

    for subject_number in range(1, subject_count + 1):
        subject_name = f"ISRUC-group{group}-{subject_number}"
        subject_sequences = os.path.join(sequences_dir, subject_name)
        subject_labels = os.path.join(labels_dir, subject_name)
        paths = []

        for sequence_name, label_name in zip(os.listdir(subject_sequences), os.listdir(subject_labels)):
            paths.append((os.path.join(subject_sequences, sequence_name), os.path.join(subject_labels, label_name)))

        subject_paths.append(paths)

    return subject_paths
