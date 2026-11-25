# adaptation/base.py

from pathlib import Path

from torch import nn


class Adaptation:
    name = "base"
    load_pretrained = True

    def prepare(self, model: nn.Module) -> dict[str, object]:
        raise NotImplementedError

    def configure_training_mode(self, model: nn.Module) -> None:
        pass

    def save_extra(self, model: nn.Module, directory: str | Path) -> dict[str, str]:
        return {}
