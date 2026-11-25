# criterion/registry.py

from criterion.supervised import SupervisedObjective


def create_objective(config=None, *, task="multiclass", label_smoothing=0.0):
    config = dict(config or {})
    if "_target_" in config:
        from hydra.utils import instantiate

        config.setdefault("task", task)
        config.setdefault("label_smoothing", label_smoothing)
        return instantiate(config)

    name = config.pop("name", "supervised")
    if name == "supervised":
        config.setdefault("task", task)
        config.setdefault("label_smoothing", label_smoothing)

        return SupervisedObjective(**config)

    raise ValueError(
        f"unsupported public objective: {name!r}; configure a method-specific objective with _target_"
    )
