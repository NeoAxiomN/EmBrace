# runtime/__init__.py

from importlib import import_module

__all__ = ["DistributedRuntime", "TerminalLog", "setup_seed", "RunSummary"]

_EXPORTS = {
    "DistributedRuntime": ("runtime.distributed", "DistributedRuntime"),
    "TerminalLog": ("runtime.logging", "TerminalLog"),
    "setup_seed": ("runtime.seed", "setup_seed"),
    "RunSummary": ("runtime.summary", "RunSummary"),
    "ModelInitializer": ("training.initialization", "ModelInitializer"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)

    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module), attribute)
    globals()[name] = value

    return value
