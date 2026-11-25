# criterion/supervised.py

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class LossOutput:
    loss: Tensor
    predictions: Tensor | None = None
    targets: Tensor | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    auxiliary_predictions: dict[str, Tensor] = field(default_factory=dict)
    extra_weight: float = 1.0


class SupervisedObjective:
    def __init__(self, task: str = "multiclass", label_smoothing: float = 0.0, class_weight=None):
        if task not in {"binary", "multiclass"}:
            raise ValueError(f"unsupported supervised task: {task!r}")

        if label_smoothing < 0:
            raise ValueError("label_smoothing must be non-negative")

        self.task = task
        self.label_smoothing = float(label_smoothing)
        self.class_weight = None

        if class_weight is not None:
            if isinstance(class_weight, str):
                raise ValueError("class_weight requires resolved weights; balanced weights need the training dataset")

            weights = torch.as_tensor(class_weight, dtype=torch.float32)
            if weights.ndim != 1 or len(weights) < 2 or not torch.isfinite(weights).all() or (weights <= 0).any():
                raise ValueError("class_weight must be a vector of finite, positive weights")
            if task == "binary" and len(weights) != 2:
                raise ValueError("binary class_weight requires two weights ordered as [class 0, class 1]")

            self.class_weight = weights.detach().clone()

    def __call__(self, model: nn.Module, batch: tuple[Tensor, Tensor]) -> LossOutput:
        inputs, targets = batch
        logits = model(inputs)
        weights = None

        if self.class_weight is not None:
            dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
            weights = self.class_weight.to(device=logits.device, dtype=dtype)

        if self.task == "multiclass":
            logits = self._move_class_dimension(logits, targets)
            loss_logits = logits.to(weights) if weights is not None else logits
            loss = F.cross_entropy(loss_logits, targets.long(), weight=weights, label_smoothing=self.label_smoothing)
        else:
            logits = self._binary_logits(logits)
            if weights is None:
                loss = F.binary_cross_entropy_with_logits(logits, targets.float().reshape_as(logits))
            else:
                labels = targets.reshape_as(logits)
                if ((labels != 0) & (labels != 1)).any():
                    raise ValueError("weighted binary targets must be class labels 0 or 1")

                losses = F.binary_cross_entropy_with_logits(logits.to(weights), labels.to(weights), reduction="none")
                sample_weights = weights[labels.long()]
                loss = (losses * sample_weights).sum() / sample_weights.sum()

        return LossOutput(loss=loss, predictions=logits, targets=targets)

    @torch.no_grad()
    def predict(self, model: nn.Module, batch: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        inputs, targets = batch
        return model(inputs), targets

    @staticmethod
    def _move_class_dimension(logits: Tensor, targets: Tensor) -> Tensor:
        if logits.ndim >= 3 and logits.ndim == targets.ndim + 1:
            if logits.shape[1] != targets.shape[1]:
                return logits.movedim(1, -1)

        return logits

    @staticmethod
    def _binary_logits(logits: Tensor) -> Tensor:
        if logits.ndim > 1 and logits.shape[-1] == 2:
            return logits[..., 1]

        return logits.squeeze(-1)
