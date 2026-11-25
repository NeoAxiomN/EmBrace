# data/labels.py

import random

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Subset, TensorDataset


def _close_dataset(dataset):
    close = getattr(dataset, "close", None)
    if callable(close):
        close()
    if isinstance(dataset, Subset):
        _close_dataset(dataset.dataset)
    elif isinstance(dataset, ConcatDataset):
        for child in dataset.datasets:
            _close_dataset(child)


def count_class_labels(dataset, num_classes: int) -> list[int]:
    if num_classes < 2:
        raise ValueError("class weighting requires at least two classes")

    counts = torch.zeros(num_classes, dtype=torch.long)
    python_state, numpy_state = random.getstate(), np.random.get_state()

    try:
        with torch.random.fork_rng(devices=[]):
            if isinstance(dataset, TensorDataset):
                labels = (dataset.tensors[1],)
            else:
                labels = (dataset[index][1] for index in range(len(dataset)))

            for target in labels:
                values = torch.as_tensor(target).detach().cpu().reshape(-1)
                if not torch.isfinite(values).all() or (values != values.long()).any():
                    raise ValueError("class weighting requires finite integer class labels")

                values = values.long()
                if ((values < 0) | (values >= num_classes)).any():
                    raise ValueError(f"training labels must be in [0, {num_classes - 1}]")

                counts += torch.bincount(values, minlength=num_classes)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        _close_dataset(dataset)

    if (counts == 0).any():
        missing = torch.where(counts == 0)[0].tolist()
        raise ValueError(f"balanced class weighting requires training samples for every class; missing {missing}")

    return counts.tolist()
