# methods/embrace/config.py

from collections.abc import Mapping
from copy import deepcopy
import math

from runtime.configuration import validate_config, validate_plan

from .models.knowledge import SUPPORTED_MODELS


def normalize_config(configuration):
    if not isinstance(configuration, Mapping):
        raise ValueError("EmBrace requires a configuration mapping")

    config = deepcopy(dict(configuration))
    validate_config(config)

    plan = config.get("plan")
    if not isinstance(plan, dict):
        raise ValueError("EmBrace requires a plan mapping")
    validate_plan(plan)

    model = config["model"]
    roles = model.get("sources")
    if not isinstance(model.get("target"), dict) or not isinstance(roles, list) or not roles:
        raise ValueError("model requires a target mapping and a non-empty sources list")

    for role in [model["target"], *roles]:
        if not isinstance(role, dict):
            raise ValueError("each EmBrace model must be a mapping")
        role["name"] = str(role.get("name", "")).lower()
        if role["name"] not in SUPPORTED_MODELS:
            raise ValueError(f"EmBrace has no alignment protocol for {role['name']!r}")
        if model.get("use_pretrained_weights", True) and not role.get("foundation_dir"):
            raise ValueError(f"missing foundation_dir for {role['name']}")

    if len({role["name"] for role in roles}) != len(roles):
        raise ValueError("EmBrace source names must be unique")

    data = config["data"]
    classes = int(data.get("num_classes", 0))
    if classes < 2:
        raise ValueError("data.num_classes must be at least 2")

    for key in ("chans", "patch_num"):
        if int(data.get(key, 0)) < 1:
            raise ValueError(f"data.{key} must be positive")

    for key in ("batch_size", "eval_batch_size"):
        if int(data.get(key, data.get("batch_size", 32))) < 1:
            raise ValueError(f"data.{key} must be positive")
    if int(data.get("num_workers", 0)) < 0:
        raise ValueError("data.num_workers must be non-negative")

    training = config["training"]
    training.setdefault("task", "binary" if classes == 2 else "multiclass")
    if training["task"] not in {"binary", "multiclass"}:
        raise ValueError("EmBrace supports binary and multiclass classification")
    if training["task"] == "binary" and classes != 2:
        raise ValueError("binary EmBrace requires data.num_classes=2")

    training.setdefault("selection_metric", "accuracy")
    allowed = {"accuracy", "bacc", "aucpr", "auroc"} if training["task"] == "binary" else {
        "accuracy", "bacc", "weighted_f1", "kappa"}
    if training["selection_metric"] not in allowed:
        raise ValueError(f"unsupported EmBrace selection metric: {training['selection_metric']!r}")

    if int(training.get("epochs", 50)) < 1:
        raise ValueError("training.epochs must be positive")
    training.setdefault("epochs", 50)
    training.setdefault("optimizer", "AdamW")
    training.setdefault("scheduler", "none")
    training.setdefault("learning_rate", 1e-4)
    training.setdefault("weight_decay", 5e-2)
    training.setdefault("clip_value", 0)

    training.setdefault("multi_lr", False)
    if type(training["multi_lr"]) is not bool:
        raise ValueError("training.multi_lr must be a boolean")

    training.setdefault("classifier_learning_rate", training["learning_rate"])
    training.setdefault("fusion_learning_rate", training["classifier_learning_rate"])
    for key in ("learning_rate", "classifier_learning_rate", "fusion_learning_rate"):
        value = float(training[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"training.{key} must be finite and non-negative")

    if not 0 <= float(training.get("label_smoothing", 0.0)) <= 1:
        raise ValueError("training.label_smoothing must be in [0, 1]")

    embrace = config.setdefault("embrace", {})
    if not isinstance(embrace, dict):
        raise ValueError("embrace must be a mapping")

    for key, default in (("weight_ce", 0.6), ("weight_emb", 0.4), ("weight_attn", 0.4)):
        value = float(embrace.setdefault(key, default))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"embrace.{key} must be finite and non-negative")
    if not any(float(embrace[key]) > 0 for key in ("weight_ce", "weight_emb", "weight_attn")):
        raise ValueError("at least one EmBrace loss weight must be positive")

    if float(embrace.get("fusor_temp", 8)) <= 0:
        raise ValueError("embrace.fusor_temp must be positive")
    for key, default in (("proj_dim", 256), ("fused_attn_layers", 1)):
        if int(embrace.get(key, default)) < 1:
            raise ValueError(f"embrace.{key} must be positive")

    return config
