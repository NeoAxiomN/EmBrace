# models/foundation/labram/training.py

import warnings

import torch
from torch import nn

from criterion import LossOutput
from training.steps import ObjectiveTrainingStep


def _save_scaler(optimizer, state):
    if optimizer.grad_scaler.is_enabled():
        state["amp_scaler"] = optimizer.grad_scaler.state_dict()


def _load_scaler(optimizer, state):
    saved = state.pop("amp_scaler", None)
    if bool(saved) != optimizer.grad_scaler.is_enabled():
        raise ValueError("LaBraM resume AMP setting must match the saved optimizer/scaler state")
    if saved:
        optimizer.grad_scaler.load_state_dict(saved)

    return state


def configure_amp(optimizer: torch.optim.Optimizer, enabled: bool):
    device = optimizer.param_groups[0]["params"][0].device
    optimizer.grad_scaler = torch.amp.GradScaler("cuda", enabled=enabled and device.type == "cuda")
    optimizer.register_state_dict_post_hook(_save_scaler)
    optimizer.register_load_state_dict_pre_hook(_load_scaler)


class LaBraMTrainingStep(ObjectiveTrainingStep):
    def run(
            self, model, objective, batch, optimizer, *,
            config, gradient_modifier=None, scheduler=None) -> LossOutput:
        scaler = optimizer.grad_scaler
        if not scaler.is_enabled():
            return super().run(model, objective, batch, optimizer, config=config,
                gradient_modifier=gradient_modifier, scheduler=scheduler)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            output = objective(model, batch)

        scaler.scale(output.loss).backward()
        scaler.unscale_(optimizer)

        if gradient_modifier is not None:
            gradient_modifier(model, optimizer)

        clip_value = float(config.get("clip_value", 0.0))
        if clip_value > 0:
            nn.utils.clip_grad_norm_(model.parameters(), clip_value)

        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            # A skipped AMP update still consumes a batch in LaBraM's schedule; only guard the
            # first step before any optimizer update so warnings.filters is not mutated every batch.
            if getattr(scheduler, "_step_count", None) == 1 and not getattr(optimizer, "_opt_called", False):
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", category=UserWarning,
                        message=r"Detected call of `lr_scheduler\.step\(\)` before `optimizer\.step\(\)`")
                    scheduler.step()
            else:
                scheduler.step()

        return output
