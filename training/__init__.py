# training/__init__.py

from importlib import import_module

__all__ = ["Engine", "ModelInitializer", "ObjectiveTrainingStep", "TrainingStep"]


def __getattr__(name):
    modules = {
        "Engine": "engine",
        "ModelInitializer": "initialization",
        "ObjectiveTrainingStep": "steps",
        "TrainingStep": "steps",
    }
    if name not in modules:
        raise AttributeError(name)

    value = getattr(import_module("training." + modules[name]), name)
    globals()[name] = value

    return value
