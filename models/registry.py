# models/registry.py

from types import SimpleNamespace
from typing import Any

from hydra.utils import instantiate
from torch import nn

from models.foundation import MODEL_BUILDERS, build_efm_model


def _namespace(config: dict[str, Any]) -> SimpleNamespace:
    dataset = config.get("dataset", {})
    if isinstance(dataset, str):
        dataset = {"name": dataset}

    model = config.get("model", {})
    model_params = dict(model.get("params", {}))
    dataset_name = str(dataset.get("name", config.get("dataset_name", "")))
    dropout = float(config.get("dropout", model.get("dropout", 0.1)))
    model_params.setdefault("dropout", dropout)

    return SimpleNamespace(
        backbone=str(config.get("name", "")),
        dataset_name=dataset_name,
        task=str(config.get("task", "multiclass")),
        num_classes=int(config.get("num_classes", dataset.get("num_classes", 2))),
        dropout=dropout,
        foundation_dir=str(config.get("foundation_dir", "")),
        use_pretrained_weights=bool(config.get("use_pretrained_weights", False)),
        dataset=SimpleNamespace(
            name=dataset_name,
            chans=int(dataset.get("chans", config.get("chans", 1))),
            patch_num=int(dataset.get("patch_num", config.get("patch_num", 1))),
            num_classes=int(dataset.get("num_classes", config.get("num_classes", 2))),
        ),
        model=SimpleNamespace(params=SimpleNamespace(**model_params)),
    )


def build_model(config: dict[str, Any]) -> nn.Module:
    if "_target_" in config:
        return instantiate(config)

    name = str(config.get("name", "")).lower()
    if name in MODEL_BUILDERS:
        return build_efm_model(_namespace(config))

    raise ValueError(f"unsupported model: {name!r}")
