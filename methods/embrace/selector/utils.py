# methods/embrace/selector/utils.py

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset


def stratified_sampling(dataset, num_classes, sample_ratio=0.2, *, max_samples=None):
    class_indices = {class_id: [] for class_id in range(num_classes)}

    for index in range(len(dataset)):
        label = dataset[index][1]
        if isinstance(label, torch.Tensor):
            label = label.reshape(-1)[0].item()
        elif isinstance(label, np.ndarray):
            label = label.reshape(-1)[0]
        label = int(label)
        if label in class_indices:
            class_indices[label].append(index)

    groups = [np.random.choice(indices, max(1, int(len(indices) * sample_ratio)), replace=False).tolist()
        for indices in class_indices.values() if indices]
    if max_samples is None or sum(map(len, groups)) <= max_samples:
        return [index for group in groups for index in group]

    representatives = [group[0] for group in groups]
    remaining = [index for group in groups for index in group[1:]]
    return representatives + np.random.choice(remaining, max_samples - len(representatives), replace=False).tolist()


def load_stratified_sampling_dataset(num_classes, batch_size, train_data_loader, val_data_loader, sample_ratio=0.2,
        *, max_samples=None):
    dataset = train_data_loader.dataset
    if val_data_loader is not None:
        dataset = ConcatDataset([dataset, val_data_loader.dataset])
    indices = stratified_sampling(dataset, num_classes, sample_ratio, max_samples=max_samples)

    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=0,
        pin_memory=train_data_loader.pin_memory, collate_fn=train_data_loader.collate_fn)
