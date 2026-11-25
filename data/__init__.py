# data/__init__.py

from importlib import import_module

__all__ = ["build_data_loaders", "create_datasets"]


def __getattr__(name):
    modules = {
        "create_datasets": "data.datasets",
        "build_data_loaders": "data.loaders",
    }
    if name not in modules:
        raise AttributeError(name)

    value = getattr(import_module(modules[name]), name)
    globals()[name] = value

    return value
