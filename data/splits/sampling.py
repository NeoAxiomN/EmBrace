# data/splits/sampling.py

import torch
from torch.utils.data import Dataset


def stratified_partition_indices(dataset: Dataset, holdout_size: int, seed: int) -> tuple[list[int], list[int]]:
    if holdout_size < 1 or holdout_size >= len(dataset):
        raise ValueError("holdout_size must be in [1, len(dataset) - 1]")

    indices_by_label: dict[int, list[int]] = {}

    for index in range(len(dataset)):
        _, label = dataset[index]
        label_index = int(torch.as_tensor(label).reshape(-1)[0].item())
        indices_by_label.setdefault(label_index, []).append(index)

    if len(indices_by_label) < 2:
        raise ValueError("stratified partitioning requires at least two classes")

    if any(len(indices) < 2 for indices in indices_by_label.values()):
        raise ValueError("every class needs at least two samples for partitioning")

    max_holdout_size = len(dataset) - len(indices_by_label)
    if holdout_size > max_holdout_size:
        raise ValueError("holdout_size leaves no fit sample for at least one class")

    class_sizes = {label: len(indices) for label, indices in indices_by_label.items()}
    total_size = len(dataset)
    holdout_counts = {label: max(1, int(holdout_size * size / total_size)) for label, size in class_sizes.items()}
    holdout_counts = {label: min(count, class_sizes[label] - 1) for label, count in holdout_counts.items()}

    while sum(holdout_counts.values()) < holdout_size:
        candidates = [label for label, size in class_sizes.items() if holdout_counts[label] < size - 1]
        if not candidates:
            raise ValueError("holdout_size leaves no fit sample for at least one class")

        label = max(
            candidates,
            key=lambda candidate: (
                holdout_size * class_sizes[candidate] / total_size - holdout_counts[candidate],
                class_sizes[candidate],
                -candidate,
            ),
        )
        holdout_counts[label] += 1

    while sum(holdout_counts.values()) > holdout_size:
        candidates = [label for label, count in holdout_counts.items() if count > 1]
        if not candidates:
            raise ValueError("holdout_size cannot preserve every class")

        label = min(
            candidates,
            key=lambda candidate: (
                holdout_size * class_sizes[candidate] / total_size - holdout_counts[candidate],
                class_sizes[candidate],
                candidate,
            ),
        )
        holdout_counts[label] -= 1

    generator = torch.Generator().manual_seed(seed)
    fit_indices = []
    holdout_indices = []

    for label in sorted(indices_by_label):
        indices = indices_by_label[label]
        order = torch.randperm(len(indices), generator=generator).tolist()
        split = holdout_counts[label]
        holdout_indices.extend(indices[position] for position in order[:split])
        fit_indices.extend(indices[position] for position in order[split:])

    return fit_indices, holdout_indices


def stratified_support_indices(dataset: Dataset, shots: int, num_classes: int) -> list[int]:
    if shots < 1:
        raise ValueError("support shots must be at least one")

    if num_classes < 2:
        raise ValueError("support selection requires at least two classes")

    selected = {label: [] for label in range(num_classes)}

    for index in range(len(dataset)):
        _, label = dataset[index]
        label_index = int(torch.as_tensor(label).reshape(-1)[0].item())
        if label_index not in selected:
            raise ValueError(f"dataset label {label_index} is outside [0, {num_classes - 1}]")

        if len(selected[label_index]) < shots:
            selected[label_index].append(index)

        if all(len(indices) == shots for indices in selected.values()):
            return [index for label in range(num_classes) for index in selected[label]]

    missing = {label: shots - len(indices) for label, indices in selected.items() if len(indices) < shots}

    raise ValueError(f"dataset cannot provide the requested support set: {missing}")
