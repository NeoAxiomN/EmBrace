# methods/embrace/__init__.py

from importlib import import_module

_EXPORTS = {
    "EmBrace": "models", "EmBraceRunner": "runner",
    "EmBraceObjective": "training", "create_dataloaders": "data",
    "create_datasets_for_embrace": "data", "create_efm_model": "models", "create_fuse_model": "models",
    "LmdbMetaFeatureDataset": "data", "MetaFeatureDataset": "data",
    "attach_meta_features": "data", "load_meta_features": "data",
    "prepare_lmdb_meta_datasets": "data",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)

    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
