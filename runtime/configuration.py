# runtime/configuration.py

from contextlib import contextmanager
from contextvars import ContextVar

from hydra.core.config_store import ConfigStore
import yaml

from runtime.paths import load_local_paths

load_local_paths()

CLI_CONFIG_NAME = "_embrace_cli"
ConfigStore.instance().store(
    name=CLI_CONFIG_NAME,
    node={
        "defaults": ["_self_", {"override /hydra/job_logging": "disabled"}],
        "hydra": {
            "output_subdir": None,
            "run": {"dir": "."},
            "sweep": {"dir": ".", "subdir": "${hydra.job.num}"},
            "job": {"chdir": False},
        },
    },
)

_CONFIGURATION = ContextVar("embrace_configuration", default=None)


def validate_config(config):
    for section in ("data", "model", "training"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"config requires a '{section}' mapping")

    for section in ("objective", "adaptation", "evaluation", "runtime"):
        if section in config and not isinstance(config[section], dict):
            raise ValueError(f"config '{section}' must be a mapping")


def validate_plan(plan):
    if not str(plan.get("name", "")).strip():
        raise ValueError("plan requires a non-empty 'name'")

    seeds = plan.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("plan 'seeds' must be a non-empty list of integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("plan 'seeds' must not contain duplicates")


class _FlowListDumper(yaml.SafeDumper):
    pass


def _represent_flow_list(dumper, value):
    node = dumper.represent_list(value)
    node.flow_style = True
    return node


_FlowListDumper.add_representer(list, _represent_flow_list)


def _dump_yaml(value):
    # Keep electrode lists on a single line, including long montages and coordinates.
    return yaml.dump(value, Dumper=_FlowListDumper, sort_keys=False, width=float("inf"))


@contextmanager
def configuration_context(configuration, provenance):
    token = _CONFIGURATION.set((configuration, provenance))

    try:
        yield
    finally:
        _CONFIGURATION.reset(token)


def write_configuration(directory):
    current = _CONFIGURATION.get()
    if current is None:
        return {}

    configuration, provenance = current
    (directory / "hydra_config.yaml").write_text(_dump_yaml(configuration))
    from hydra.core.hydra_config import HydraConfig

    if HydraConfig.initialized():
        (directory / "overrides.yaml").write_text(_dump_yaml(list(HydraConfig.get().overrides.task)))

    return {"configuration_system": "hydra", "provenance": provenance}
