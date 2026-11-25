# evaluation/classifier.py

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from models import build_model
from criterion import SupervisedObjective
from evaluation.classification import MetricCollection


def _evaluate(
        model: nn.Module, loader: DataLoader, task: str,
        num_classes: int, device: torch.device) -> tuple[dict[str, float], list[list[int]]]:
    objective = SupervisedObjective(task=task)
    metrics = MetricCollection(task=task)
    predictions, targets = [], []
    model.eval()

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=device.type == "cuda")
            logits, batch_targets = objective.predict(model, (inputs, labels))
            predictions.append(logits.detach().cpu())
            targets.append(batch_targets.detach().cpu())

    if not predictions:
        raise ValueError("evaluation loader is empty")

    logits = torch.cat(predictions)
    labels = torch.cat(targets)

    return (metrics.compute(logits, labels), metrics.confusion_matrix(logits, labels, num_classes))
