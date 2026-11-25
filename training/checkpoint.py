# training/checkpoint.py

from collections.abc import Mapping
from pathlib import Path
import random

import numpy as np
import torch


def state_dict_from_payload(payload):
    if isinstance(payload, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            value = payload.get(key)
            if isinstance(value, Mapping):
                return dict(value)

        if all(isinstance(key, str) for key in payload):
            return dict(payload)

    raise ValueError("checkpoint must contain a model state dictionary")


def load_weights(model, path, *, strict=False):
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = state_dict_from_payload(payload)
    model_state = model.state_dict()

    candidates = [state]

    for prefix in ("module.", "model."):
        candidates.append(
            {key.removeprefix(prefix): value
            for key, value in state.items()
            if key.startswith(prefix)}
        )

    state = max(candidates, key=lambda candidate: len(set(candidate).intersection(model_state)))
    if not set(state).intersection(model_state):
        raise RuntimeError(f"checkpoint has no parameters matching model: {checkpoint_path}")

    return model.load_state_dict(state, strict=strict)


def capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_training_state(path, model, optimizer, scheduler, *, progress, rng_states):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "progress": progress,
            "rng_states": rng_states,
        },
        temporary,
    )

    temporary.replace(path)


def load_training_state(path, model, optimizer, scheduler, *, rank=0, world_size=1):
    state = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False)
    required = {"model", "optimizer", "scheduler", "progress", "rng_states"}
    if not isinstance(state, Mapping) or not required.issubset(state):
        raise ValueError(
            "resume requires a full training checkpoint with model, optimizer, " "scheduler, progress, and rng_states"
        )

    if len(state["rng_states"]) != world_size:
        raise ValueError("resume world_size must match the saved run")

    if (scheduler is None) != (state["scheduler"] is None):
        raise ValueError("resume scheduler must match the saved run")

    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])

    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])

    return state["progress"], state["rng_states"][rank]
