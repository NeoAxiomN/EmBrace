# training/optim.py

from typing import Any

import torch
from torch import nn


class _TimmCosineScheduler:
    def __init__(self, optimizer, **options):
        from timm.scheduler.cosine_lr import CosineLRScheduler

        self._scheduler = CosineLRScheduler(optimizer, **options)
        self.num_updates = 0

    def step(self):
        self.num_updates += 1
        self._scheduler.step_update(num_updates=self.num_updates)

    def state_dict(self):
        return {"num_updates": self.num_updates, "scheduler": self._scheduler.state_dict()}

    def load_state_dict(self, state):
        if not {"num_updates", "scheduler"}.issubset(state):
            raise ValueError("cosine_timm resume requires a matching cosine_timm scheduler state")
        self._scheduler.load_state_dict(state["scheduler"])
        self.num_updates = state["num_updates"]


class OptimizerFactory:
    def __init__(self, model: nn.Module, objective: Any, config: dict[str, Any]):
        self.model = model
        self.objective = objective
        self.config = config

    def create_optimizer(self) -> torch.optim.Optimizer:
        optimizer_groups = getattr(self.objective, "optimizer_groups", None)
        if callable(optimizer_groups):
            parameters = optimizer_groups(self.model, self.config)
        else:
            parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
            if not parameters:
                raise ValueError("model has no trainable parameters")

        name = str(self.config.get("optimizer", "AdamW")).lower()
        lr = float(self.config.get("learning_rate", 1e-3))
        weight_decay = float(self.config.get("weight_decay", 0.0))

        if name == "adamw":
            return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)

        if name == "sgd":
            return torch.optim.SGD(
                parameters, lr=lr, weight_decay=weight_decay,
                momentum=float(self.config.get("momentum", 0.9)),
            )

        raise ValueError(f"unsupported optimizer: {name!r}")

    def create_scheduler(self, optimizer, epochs: int, steps_per_epoch: int):
        name = str(self.config.get("scheduler", "none")).lower()
        if name == "none":
            return None

        if name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(epochs * steps_per_epoch, 1),
                eta_min=float(self.config.get("min_learning_rate", 0.0))
            )

        if name == "cosine_timm":
            warmup_epochs = float(self.config.get("warmup_epochs", 0.0))

            if epochs <= 0 or steps_per_epoch <= 0:
                raise ValueError("cosine_timm requires positive epochs and steps_per_epoch")
            if not 0 <= warmup_epochs < epochs:
                raise ValueError("warmup_epochs must be non-negative and less than epochs")

            total_steps = epochs * steps_per_epoch
            warmup_steps = int(warmup_epochs * steps_per_epoch)
            warmup_prefix = bool(self.config.get("warmup_prefix", False))

            return _TimmCosineScheduler(
                optimizer,
                t_initial=total_steps - warmup_steps if warmup_prefix else total_steps,
                lr_min=float(self.config.get("min_learning_rate", 0.0)),
                warmup_t=warmup_steps,
                warmup_lr_init=float(self.config.get("warmup_lr_init", 0.0)),
                warmup_prefix=warmup_prefix,
                t_in_epochs=False,
            )

        raise ValueError(f"unsupported scheduler: {name!r}")
