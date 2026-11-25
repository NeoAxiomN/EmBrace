# training/batches.py

from typing import Any

import torch
from torch import Tensor


def move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device, non_blocking=True)

    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)

    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]

    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}

    return value


def collect_extras(target: dict[str, float], extras: dict[str, Any]):
    for name, value in extras.items():
        if isinstance(value, Tensor):
            if value.numel() != 1:
                continue

            value = value.detach().item()

        if isinstance(value, (int, float)):
            target[name] = target.get(name, 0.0) + float(value)


def average_extras(values: dict[str, float], count: int) -> dict[str, float]:
    if count < 1:
        return {}

    return {name: value / count for name, value in values.items()}
