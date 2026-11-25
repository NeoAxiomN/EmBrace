# adaptation/__init__.py

from collections.abc import Mapping

from adaptation.base import Adaptation
from adaptation.finetune import Finetune, FromScratch

_ADAPTATIONS = {
    "finetune": Finetune,
    "from_scratch": FromScratch,
}


def create_adaptation(name: str = "finetune", config: Mapping | None = None) -> Adaptation:
    constructor = _ADAPTATIONS.get(name.strip().lower())
    if constructor is None:
        raise ValueError(f"unsupported adaptation: {name!r}")
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("adaptation parameters must be a mapping")

    settings = {} if config is None else dict(config)
    if settings:
        raise ValueError(f"{name} does not accept adaptation parameters")
    return constructor()


__all__ = [
    "Adaptation", "Finetune", "FromScratch", "create_adaptation",
]
