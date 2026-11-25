# training/initialization.py

from collections.abc import Mapping
from typing import Any
import random

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.parameter import UninitializedParameter
from torch.utils.data import DataLoader


class ModelInitializer:
    def __init__(self, device: torch.device):
        self.device = device

    def initialize(self, model: nn.Module, loader: DataLoader):
        if not any(isinstance(parameter, UninitializedParameter) for parameter in model.parameters()):
            return

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        was_training = model.training
        devices = []
        if self.device.type == "cuda":
            devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()]

        with torch.random.fork_rng(devices=devices):
            try:
                # Leave the training loader's sampler and workers untouched.
                sample_loader = DataLoader(
                    loader.dataset, batch_size=loader.batch_size, shuffle=False,
                    num_workers=0, collate_fn=loader.collate_fn,
                )
                try:
                    raw_batch = next(iter(sample_loader))
                except StopIteration as error:
                    raise ValueError("cannot initialize a lazy model from an empty training loader") from error

                inputs = self._move(self._inputs(raw_batch))
                model.to(self.device)
                model.eval()
                with torch.no_grad():
                    model(inputs)
            finally:
                model.train(was_training)
                random.setstate(python_state)
                np.random.set_state(numpy_state)

                # Release LMDB handles before DataLoader workers fork.
                close = getattr(loader.dataset, "close", None)
                if callable(close):
                    close()

    @staticmethod
    def _inputs(batch: Any) -> Any:
        if isinstance(batch, (tuple, list)):
            if not batch:
                raise ValueError("training batch does not contain model inputs")
            return batch[0]

        if isinstance(batch, Mapping):
            for key in ("inputs", "input", "x", "data"):
                if key in batch:
                    return batch[key]
            raise ValueError("training batch mapping does not contain model inputs")

        return batch

    def _move(self, value: Any) -> Any:
        if isinstance(value, Tensor):
            return value.to(self.device, non_blocking=True)
        if isinstance(value, tuple):
            return tuple(self._move(item) for item in value)
        if isinstance(value, list):
            return [self._move(item) for item in value]
        if isinstance(value, Mapping):
            return {key: self._move(item) for key, item in value.items()}

        return value
