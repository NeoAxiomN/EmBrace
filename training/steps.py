# training/steps.py

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn

from criterion import LossOutput


class TrainingStep(ABC):
    @abstractmethod
    def run(self, model: nn.Module, objective: Any, batch: Any, optimizer: torch.optim.Optimizer, *,
            config: dict[str, Any], gradient_modifier=None, scheduler=None) -> LossOutput:
        pass


class ObjectiveTrainingStep(TrainingStep):
    def run(self, model: nn.Module, objective: Any, batch: Any, optimizer: torch.optim.Optimizer, *,
            config: dict[str, Any], gradient_modifier=None, scheduler=None) -> LossOutput:
        optimizer.zero_grad(set_to_none=True)

        output: LossOutput = objective(model, batch)
        output.loss.backward()

        if gradient_modifier is not None:
            gradient_modifier(model, optimizer)

        clip_value = float(config.get("clip_value", 0.0))
        if clip_value > 0:
            nn.utils.clip_grad_norm_(model.parameters(), clip_value)

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        return output
