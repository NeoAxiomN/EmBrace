# models/foundation/efm.py

from abc import ABC
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

from torch import nn


class BaseEEGFoundationModel(ABC, nn.Module):
    def __init__(self, backbone, classifier):
        super().__init__()
        self.backbone = backbone
        self.classifier = classifier

    def forward_features(self, x, **kwargs):
        return self.backbone(x)

    def forward(self, x, **kwargs):
        return self.classifier(self.forward_features(x, **kwargs))


_MODEL_IMPORTS = {
    "cbramod": ("models.foundation.cbramod", "CBraMod"),
    "codebrain": ("models.foundation.codebrain", "CodeBrain"),
    "csbrain": ("models.foundation.csbrain", "CSBrain"),
    "labram": ("models.foundation.labram", "LaBraM"),
}


class _ModelBuilders(Mapping):
    def __getitem__(self, name):
        module, attribute = _MODEL_IMPORTS[name]
        return getattr(import_module(module), attribute)

    def __iter__(self):
        return iter(_MODEL_IMPORTS)

    def __len__(self):
        return len(_MODEL_IMPORTS)

    def __contains__(self, name):
        # Mapping's default membership check calls __getitem__, importing every
        # selected entry while the registry is only checking which family owns it.
        return name in _MODEL_IMPORTS


MODEL_BUILDERS = _ModelBuilders()


def __getattr__(name):
    for module, attribute in _MODEL_IMPORTS.values():
        if name == attribute:
            value = getattr(import_module(module), attribute)
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_efm_model(args: Any, *, use_pretrained_weights: bool | None = None):
    pretrained = (
        bool(getattr(args, "use_pretrained_weights", False))
        if use_pretrained_weights is None else bool(use_pretrained_weights)
    )
    foundation_dir = str(getattr(args, "foundation_dir", "") or "").strip()

    if pretrained:
        if not foundation_dir:
            raise ValueError(f"{args.backbone} requires --foundation_dir when pretrained weights are enabled")
        if not Path(foundation_dir).exists():
            raise FileNotFoundError(f"foundation checkpoint does not exist: {foundation_dir}")

    num_classes = 1 if args.task == "binary" else args.num_classes
    model_options = {"dropout": args.dropout}

    return MODEL_BUILDERS[args.backbone](
        dataset=args.dataset_name,
        num_classes=num_classes,
        use_pretrained_weights=pretrained,
        foundation_dir=foundation_dir,
        **model_options
    )


__all__ = ["BaseEEGFoundationModel", "MODEL_BUILDERS", "build_efm_model"]
