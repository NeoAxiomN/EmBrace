# runtime/summary.py

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from runtime.distributed import DistributedRuntime


class RunSummary:
    metric_names = {
        "multiclass": ("bacc", "weighted_f1", "kappa"),
        "binary": ("bacc", "aucpr", "auroc"),
        "reconstruction": ("reconstruction_mse", "reconstruction_nmse", "reconstruction_correlation"),
    }

    @classmethod
    def build(cls, run_dir: str | Path, run_id: str, seeds: list[int]) -> dict[str, Any]:
        grouped: dict[str, dict[str, float]] = {}

        for seed in seeds:
            result_path = Path(run_dir) / f"seed-{seed}" / "results.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))

            for name, value in result["test"].items():
                grouped.setdefault(name, {})[str(seed)] = float(value)

        metrics = {}

        for name, values in grouped.items():
            measurements = list(values.values())
            mean = sum(measurements) / len(measurements)
            std = math.sqrt(sum((value - mean) ** 2 for value in measurements) / len(measurements))
            metrics[name] = {"mean": mean, "std": std, "values": values}

        priority = ("bacc", "weighted_f1", "kappa", "aucpr", "auroc")
        ordered_metrics = {name: metrics[name] for name in priority if name in metrics}
        ordered_metrics.update({name: value for name, value in metrics.items() if name not in ordered_metrics})

        return {"metrics": ordered_metrics, "run_id": run_id}

    @classmethod
    def write_done_marker(cls, run_dir: str | Path, summary: dict[str, Any], task: str) -> Path:
        names = cls.metric_names.get(task)
        if names is None:
            raise ValueError(f"unsupported classification task: {task!r}")

        try:
            values = {name: float(summary["metrics"][name]["mean"]) for name in names}
        except KeyError as error:
            raise ValueError(f"summary is missing metric: {error.args[0]!r}") from error

        return cls._write_metric_marker(run_dir, values)

    @classmethod
    def write_seed_done_marker(
            cls, seed_dir: str | Path, result: dict[str, Any] | None, task: str, *,
            runtime: "DistributedRuntime | None" = None) -> Path | None:
        if runtime is not None:
            marker = None
            error = None

            if runtime.is_primary:
                try:
                    marker = cls.write_seed_done_marker(seed_dir, result, task)
                except Exception as exc:
                    error = f"failed to write seed completion marker in {seed_dir}: " f"{type(exc).__name__}: {exc}"

            error = runtime.broadcast(error)
            if error is not None:
                raise RuntimeError(error)

            return marker

        names = cls.metric_names.get(task)
        if names is None:
            raise ValueError(f"unsupported seed task: {task!r}")

        if result is None:
            raise ValueError("seed result is missing")

        metrics = result["test"]
        values = {name: float(metrics[name]) for name in names}

        return cls._write_metric_marker(seed_dir, values)

    @classmethod
    def _write_metric_marker(cls, directory: str | Path, values: dict[str, float]) -> Path:
        filename = "_".join(f"{cls._short_name(name)}-{value:.4f}" for name, value in values.items())

        marker_path = Path(directory) / f"{filename}.done"
        temporary = None

        try:
            with NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=directory, prefix=".done-",
                    suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write("\n".join(f"{cls._short_name(name)}={value:.4f}" for name, value in values.items()) + "\n")

            temporary.replace(marker_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

        return marker_path

    @staticmethod
    def _short_name(name: str) -> str:
        names = {
            "weighted_f1": "f1",
            "reconstruction_mse": "mse",
            "reconstruction_nmse": "nmse",
            "reconstruction_correlation": "corr",
        }
        return names.get(name, name)
