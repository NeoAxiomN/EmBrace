# methods/embrace/runner.py

from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
import json

from hydra.utils import instantiate

from evaluation.classification import MetricCollection
from runtime import DistributedRuntime, RunSummary, TerminalLog, setup_seed
from runtime.experiment import create_experiment
from runtime.version import project_version
from training import Engine, ModelInitializer
from training.checkpoint import load_weights
from training.optim import OptimizerFactory

from .config import normalize_config
from .data import close_datasets, create_dataloaders, create_datasets_for_embrace
from .models import create_fuse_model
from .training import EmBraceEvaluator, EmBraceObjective, EmBraceReporter


def _validate_sample_shape(sample, data):
    expected = (int(data["chans"]), int(data["patch_num"]), 200)
    valid_shapes = (expected,)
    if data["name"] in {"isruc-s1", "isruc-s3"}:
        channels, patches, patch_size = expected
        valid_shapes = ((20, *expected), (20, channels, patches * patch_size))

    actual = tuple(sample.shape)
    if actual not in valid_shapes:
        raise ValueError(f"EmBrace expects a sample shaped {' or '.join(map(str, valid_shapes))}, got {actual}")


class EmBraceRunner:
    def __init__(self, config: Mapping, *, root=None):
        self.config = normalize_config(config)
        self.plan = self.config.pop("plan")
        self.seeds = list(self.plan["seeds"])
        self.project_root = (Path(root).expanduser().resolve() if root is not None
            else Path(__file__).resolve().parents[2])

    def run(self) -> Path | None:
        settings = self.config.get("runtime", {})
        runtime = DistributedRuntime.from_environment(bool(settings.get("ddp", False)),
            str(settings.get("device", "auto")), bool(settings.get("ddp_find_unused_parameters", True)),
            bool(settings.get("ddp_static_graph", False)))
        task = self.config["training"]["task"]

        try:
            run_dir, run_id = create_experiment(
                runtime=runtime, plan=self.plan, config=self.config, seeds=self.seeds, method="embrace",
                root=self.project_root, version=project_version(self.project_root),
                metadata={
                    "dataset": self.config["data"]["name"],
                    "target": self.config["model"]["target"]["name"],
                    "sources": [source["name"] for source in self.config["model"]["sources"]],
                },
            )

            logging = TerminalLog(run_dir / "logs/run.log") if runtime.is_primary else nullcontext()
            with logging:
                for seed in self.seeds:
                    if runtime.is_primary:
                        print(f"starting seed {seed}")

                    result = self._run_seed(seed, run_dir, runtime)

                    error = None
                    if runtime.is_primary:
                        try:
                            self._save_seed(run_dir / f"seed-{seed}", result)
                        except Exception as exception:
                            error = f"failed to save EmBrace seed {seed}: {exception}"

                    error = runtime.broadcast(error)
                    if error:
                        raise RuntimeError(error)

                    RunSummary.write_seed_done_marker(run_dir / f"seed-{seed}", result, task, runtime=runtime)
                    if runtime.is_primary:
                        print(f"finished seed {seed} at epoch {result['best_epoch']}")
                    runtime.barrier()

                error = None
                if runtime.is_primary:
                    try:
                        self._save_summary(run_dir, run_id, task)
                    except Exception as exception:
                        error = f"failed to save EmBrace summary: {exception}"

                error = runtime.broadcast(error)
                if error:
                    raise RuntimeError(error)

                return run_dir if runtime.is_primary else None
        finally:
            runtime.close()

    def _run_seed(self, seed, run_dir, runtime):
        setup_seed(seed)

        data, model_config = self.config["data"], self.config["model"]
        options = dict(self.config.get("embrace", {}))
        using_meta = bool(options.pop("using_meta_features", True))
        meta_dir = options.pop("meta_features_dir", None)
        options.pop("meta_features_dirs", None)
        options.pop("zcr_version", None)
        weights = {
            key: float(options.pop(key, default))
            for key, default in (("weight_ce", 0.6), ("weight_emb", 0.4), ("weight_attn", 0.4))
        }

        datasets = create_datasets_for_embrace(data["name"], data["path"], data.get("scale"),
            using_meta_features=using_meta, meta_dir=meta_dir)
        model, loaders = None, {}

        try:
            try:
                sample = datasets["train"][0][0]
                _validate_sample_shape(sample, data)
            finally:
                close_datasets(datasets)

            loaders = create_dataloaders(datasets, int(data.get("batch_size", 32)),
                int(data.get("eval_batch_size", data.get("batch_size", 32))),
                num_workers=int(data.get("num_workers", 0)),
                pin_memory=bool(data.get("pin_memory", True)) and runtime.device.type == "cuda",
                persistent_workers=bool(data.get("persistent_workers", False)))

            model = create_fuse_model(model_config["target"]["name"],
                [source["name"] for source in model_config["sources"]], dataset=data["name"],
                chans=int(data["chans"]), patch_num=int(data["patch_num"]), num_classes=int(data["num_classes"]),
                dropout=float(model_config.get("dropout", 0.1)),
                use_pretrained_weights=bool(model_config.get("use_pretrained_weights", True)),
                model_specs=model_config, using_meta_features=using_meta, **options)
            ModelInitializer(runtime.device).initialize(model, loaders["train"])

            checkpoint = self.config["training"].get("checkpoint")
            if checkpoint:
                load_weights(model, str(checkpoint).format(seed=seed))

            training = dict(
                self.config["training"], seed=seed, num_classes=int(data["num_classes"]),
                epoch_checkpoint_dir=str(run_dir / f"seed-{seed}/epoch_checkpoints"),
            )

            objective = EmBraceObjective(
                training["task"], **weights, label_smoothing=float(training.get("label_smoothing", 0.0)),
            )
            optimizer_factory = (
                instantiate(training["optimizer_factory"])
                if training.get("optimizer_factory") else OptimizerFactory
            )
            training_step = instantiate(training.get("training_step"))

            engine = Engine(
                model, objective, runtime=runtime, config=training,
                metrics=MetricCollection(task=training["task"]), evaluator_class=EmBraceEvaluator,
                reporter_class=EmBraceReporter, optimizer_factory_class=optimizer_factory,
                training_step=training_step,
            )

            return engine.fit(loaders, run_dir / f"seed-{seed}/checkpoints/best.pt")
        finally:
            if model is not None:
                model.close()

            for loader in loaders.values():
                iterator = getattr(loader, "_iterator", None)
                if iterator is not None:
                    iterator._shutdown_workers()
                    loader._iterator = None

            close_datasets(datasets)

    @staticmethod
    def _save_seed(directory, result):
        directory.mkdir(parents=True, exist_ok=True)

        (directory / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        matrices = result["confusion_matrix"]
        (directory / "confusion_matrix.json").write_text(json.dumps(matrices, indent=2) + "\n", encoding="utf-8")

        lines = []

        for split, matrix in matrices.items():
            lines.extend((f"[{split}]", "rows=true, cols=pred"))
            if matrix is None:
                lines.append("unavailable")
            else:
                lines.extend(" ".join(str(value) for value in row) for row in matrix)
            lines.append("")

        (directory / "confusion_matrix.txt").write_text("\n".join(lines), encoding="utf-8")

    def _save_summary(self, run_dir, run_id, task):
        summary = RunSummary.build(run_dir, run_id, self.seeds)
        summary.update(name=self.plan["name"], method="embrace", seeds=self.seeds,
            version=project_version(self.project_root))

        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        RunSummary.write_done_marker(run_dir, summary, task)

        print("experiment complete")
        print(f"saved EmBrace experiment: {run_dir}")
