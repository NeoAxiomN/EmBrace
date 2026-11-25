# runtime/paths.py

import os
from pathlib import Path

import yaml


_PREFIXES = ("DATA_", "WEIGHTS_", "META_", "EMBRACE_META_")


def load_local_paths(path=None):
    configured = path if path is not None else os.environ.get("EMBRACE_PATHS_FILE")
    if configured is None:
        source = Path(__file__).resolve().parents[1] / "paths.local.yaml"
    else:
        source = Path(configured).expanduser()
    if configured is None and not source.exists():
        return

    with source.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    if not isinstance(values, dict):
        raise ValueError(f"Local paths must be a mapping: {source}")

    for key, value in values.items():
        if not isinstance(key, str) or not (key == "RUNS_DIR" or key.startswith(_PREFIXES)):
            raise ValueError(f"Unsupported local path variable {key!r}: {source}")
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Local path {key} must be a non-empty string or null: {source}")

    for key, value in values.items():
        if value is not None:
            os.environ.setdefault(key, os.path.expanduser(value))
