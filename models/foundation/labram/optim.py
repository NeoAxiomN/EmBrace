# models/foundation/labram/optim.py

import math

import torch
from torch import nn

from models.foundation.labram.training import configure_amp
from training.optim import OptimizerFactory


class LaBraMCosineScheduler(torch.optim.lr_scheduler.LRScheduler):
    def __init__(self, optimizer, total_steps, warmup_steps=0, min_lr=0.0, warmup_lr_init=0.0):
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        self.warmup_lr_init = warmup_lr_init

        super().__init__(optimizer)

    def get_lr(self):
        step = min(self.last_epoch, self.total_steps)
        rates = []

        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            if step < self.warmup_steps:
                progress = step / max(self.warmup_steps - 1, 1)
                lr = self.warmup_lr_init + (base_lr - self.warmup_lr_init) * progress
            else:
                progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

            rates.append(lr * group.get("lr_scale", 1.0))

        return rates


class LaBraMOptimizerFactory(OptimizerFactory):
    def __init__(self, model, objective, config, *, model_path=""):
        super().__init__(model, objective, config)
        self.model_path = model_path

    def _parameter_groups(self, lr, weight_decay, layer_decay):
        model = self.model
        if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
            model = model.module

        layer_model = model.get_submodule(self.model_path) if self.model_path else model
        backbone = layer_model.backbone
        depth = backbone.get_num_layers()
        skip_decay = backbone.no_weight_decay()
        names = {
            id(parameter): name.removeprefix("backbone.")
            for name, parameter in layer_model.named_parameters()
        }

        optimizer_groups = getattr(self.objective, "optimizer_groups", None)
        parameters = optimizer_groups(self.model, self.config) if callable(optimizer_groups) else model.parameters()
        groups = list(parameters)
        if groups and not isinstance(groups[0], dict):
            groups = [{"params": groups}]

        result = []
        for group in groups:
            group_lr = float(group.get("lr", lr))
            group_decay = float(group.get("weight_decay", weight_decay))
            parameters = group["params"]
            if isinstance(parameters, torch.Tensor):
                parameters = [parameters]

            selected = {}
            for parameter in parameters:
                if not parameter.requires_grad:
                    continue

                name = names.get(id(parameter), "")
                layer = depth + 1
                if name in {"cls_token", "mask_token", "pos_embed"} or name.startswith("patch_embed."):
                    layer = 0
                elif name.startswith("blocks."):
                    layer = int(name.split(".")[1]) + 1

                decay = 0.0 if parameter.ndim <= 1 or name.endswith(".bias") or name in skip_decay else group_decay
                selected.setdefault((layer, decay), []).append(parameter)

            for (layer, decay), parameters in selected.items():
                scale = layer_decay ** (depth + 1 - layer)
                # Both cosine schedulers apply lr_scale to this unscaled initial_lr exactly once.
                result.append({
                    **group, "params": parameters, "weight_decay": decay,
                    "lr": group_lr * scale, "initial_lr": group_lr, "lr_scale": scale
                })

        if not result:
            raise ValueError("model has no trainable parameters")

        return result

    def create_optimizer(self) -> torch.optim.Optimizer:
        name = str(self.config.get("optimizer", "AdamW")).lower()
        lr = float(self.config.get("learning_rate", 1e-3))
        weight_decay = float(self.config.get("weight_decay", 0.0))
        layer_decay = float(self.config.get("layerwise_lr_decay", 1.0))
        if not 0 < layer_decay <= 1:
            raise ValueError("layerwise_lr_decay must be in (0, 1]")

        parameters = self._parameter_groups(lr, weight_decay, layer_decay)
        if name == "adamw":
            optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
        elif name == "sgd":
            optimizer = torch.optim.SGD(parameters, lr=lr, weight_decay=weight_decay,
                momentum=float(self.config.get("momentum", 0.9)))
        else:
            raise ValueError(f"unsupported optimizer: {name!r}")

        configure_amp(optimizer, bool(self.config.get("amp", False)))
        return optimizer

    def create_scheduler(self, optimizer, epochs: int, steps_per_epoch: int):
        name = str(self.config.get("scheduler", "none")).lower()
        if name != "cosine":
            return super().create_scheduler(optimizer, epochs, steps_per_epoch)

        warmup_epochs = float(self.config.get("warmup_epochs", 0.0))
        if epochs <= 0 or steps_per_epoch <= 0:
            raise ValueError("LaBraM cosine requires positive epochs and steps_per_epoch")
        if not 0 <= warmup_epochs < epochs:
            raise ValueError("warmup_epochs must be non-negative and less than epochs")

        return LaBraMCosineScheduler(
            optimizer, total_steps=epochs * steps_per_epoch,
            warmup_steps=int(warmup_epochs * steps_per_epoch),
            min_lr=float(self.config.get("min_learning_rate", 0.0)),
            warmup_lr_init=float(self.config.get("warmup_lr_init", 0.0))
        )
