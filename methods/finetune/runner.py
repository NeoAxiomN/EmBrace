# methods/finetune/runner.py

import json
from pathlib import Path
from collections.abc import Mapping
from copy import deepcopy

from hydra.utils import instantiate

from adaptation import create_adaptation
from criterion import create_objective
from data import build_data_loaders
from data.labels import count_class_labels
from evaluation.classification import ClassificationMetrics, MetricCollection
from evaluation.protocols import ClassificationEvaluator
from models import build_model
from runtime import DistributedRuntime, RunSummary, TerminalLog, setup_seed
from runtime.experiment import create_experiment
from runtime.version import project_version
from runtime.configuration import validate_config, validate_plan
from training import Engine, ModelInitializer
from training.checkpoint import load_weights
from training.optim import OptimizerFactory
from training.reporting import TrainingReporter


class FinetuneRunner:
    def __init__(self, config: Mapping, *, root=None, reporter_class: type[TrainingReporter] = TrainingReporter):
        if not isinstance(config, Mapping):
            raise ValueError("fine tuning requires a configuration mapping")

        self.config = deepcopy(dict(config))
        self.plan = self.config.pop("plan", None)
        if not isinstance(self.plan, dict):
            raise ValueError("fine tuning requires a plan mapping")
        validate_config(self.config)
        validate_plan(self.plan)

        self.reporter_class = reporter_class
        self.seeds = list(self.plan["seeds"])
        self.project_root = (
            Path(root).expanduser().resolve()
            if root is not None else Path(__file__).resolve().parents[2]
        )

    def run(self) -> Path | None:
        training = self.config["training"]
        task = str(training.get("task", "multiclass")).lower()
        if task not in {"binary", "multiclass"}:
            raise ValueError(f"unsupported training task: {task!r}")

        selection_metric = ClassificationMetrics.resolve_selection_metric(task, training.get("selection_metric"))
        adaptation_settings = dict(self.config.get("adaptation", {}))
        name = adaptation_settings.pop("name", "finetune")
        adaptation = create_adaptation(name, adaptation_settings)

        if not adaptation.load_pretrained:
            self.config["model"]["use_pretrained_weights"] = False
            self.config["model"].pop("checkpoint", None)
            training.pop("checkpoint", None)
        elif not (
                self.config["model"].get("use_pretrained_weights")
                or training.get("checkpoint") or training.get("resume")):
            raise ValueError(
                f"{adaptation.name} requires pretrained weights: enable model.use_pretrained_weights "
                "with model.foundation_dir, or provide training.checkpoint or training.resume"
            )

        settings = self.config.get("runtime", {})
        runtime = DistributedRuntime.from_environment(
            bool(settings.get("ddp", False)),
            str(settings.get("device", "auto")),
            bool(settings.get("ddp_find_unused_parameters", False)),
            bool(settings.get("ddp_static_graph", False))
        )

        try:
            run_dir, run_id = create_experiment(runtime=runtime, plan=self.plan, config=self.config, seeds=self.seeds,
                method="finetune", root=self.project_root, version=project_version(self.project_root))

            with TerminalLog(run_dir / "logs" / "run.log"):
                for seed in self.seeds:
                    if runtime.is_primary:
                        self._log(run_dir, f"starting seed {seed}")

                    result = self._run_seed(runtime, run_dir, seed, task, selection_metric, adaptation)
                    RunSummary.write_seed_done_marker(run_dir / f"seed-{seed}", result, task, runtime=runtime)
                    if runtime.is_primary:
                        self._log(run_dir, f"finished seed {seed} at epoch {result['best_epoch']}")
                    runtime.barrier()

                if runtime.is_primary:
                    self._save_summary(run_dir, run_id, task)
                    return run_dir
                return None
        finally:
            runtime.close()

    def _run_seed(self, runtime, run_dir, seed, task, selection_metric, adaptation):
        setup_seed(seed)
        loaders = build_data_loaders(self.config["data"], seed, runtime.device)
        model = build_model(self._model_config(task))
        ModelInitializer(runtime.device).initialize(model, loaders["train"])

        checkpoint = self.config["training"].get("checkpoint")
        if checkpoint:
            load_weights(model, str(checkpoint).format(seed=seed), strict=True)

        # Once per seed, the primary process counts all training labels to compute w_c = N / (K * n_c).
        # Broadcast weights or errors so all DDP ranks use the same weights or fail together.
        objective_settings = dict(self.config.get("objective") or {})
        if objective_settings.get("class_weight") == "balanced":
            weights, error = None, None
            if runtime.is_primary:
                try:
                    counts = count_class_labels(loaders["train"].dataset, int(self.config["data"]["num_classes"]))
                    weights = [sum(counts) / (len(counts) * count) for count in counts]
                except Exception as exc:
                    error = f"failed to compute balanced class weights: {type(exc).__name__}: {exc}"

            weights, error = runtime.broadcast((weights, error))
            if error is not None:
                raise ValueError(error)

            objective_settings["class_weight"] = weights
            if runtime.is_primary:
                self._log(run_dir, f"seed {seed} balanced class weights: {weights}")

        training = self._stage_config(run_dir, seed, task, selection_metric, adaptation.name)
        adaptation.prepare(model)

        objective = create_objective(
            objective_settings,
            task=task,
            label_smoothing=float(training.get("label_smoothing", 0.0)),
        )
        optimizer_factory = (
            instantiate(training["optimizer_factory"])
            if training.get("optimizer_factory") else OptimizerFactory
        )
        training_step = instantiate(training.get("training_step"))
        evaluator = (
            instantiate(self.config["evaluation"])
            if self.config.get("evaluation") else ClassificationEvaluator
        )

        engine = Engine(
            model, objective, runtime=runtime, config=training,
            metrics=MetricCollection(task=task), reporter_class=self.reporter_class,
            optimizer_factory_class=optimizer_factory, training_step=training_step,
            evaluator_class=evaluator, training_mode=adaptation.configure_training_mode,
        )

        result = engine.fit(loaders, run_dir / f"seed-{seed}" / "checkpoints" / "best.pt")
        if not runtime.is_primary:
            return None

        seed_dir = run_dir / f"seed-{seed}"
        result = dict(result)
        adaptation.save_extra(engine.model, seed_dir / "checkpoints")
        self._save_seed(seed_dir, result)

        return result

    def _model_config(self, task):
        data = self.config["data"]
        model = dict(self.config["model"])
        model.setdefault("dataset", dict(data))
        model.setdefault("task", task)

        if task == "binary":
            model["num_classes"] = 1
            if isinstance(model["dataset"], dict):
                model["dataset"]["num_classes"] = 1
        return model

    def _stage_config(self, run_dir, seed, task, selection_metric, stage_name):
        training = self.config["training"]
        overrides = training.get(stage_name, {})
        if not isinstance(overrides, dict):
            raise ValueError(f"training.{stage_name} must be a mapping")

        return {
            **training,
            "num_classes": int(self.config["data"]["num_classes"]),
            **overrides,
            "adaptation_name": stage_name,
            "seed": seed,
            "task": task,
            "selection_metric": selection_metric,
            "epoch_checkpoint_dir": str(run_dir / f"seed-{seed}" / "epoch_checkpoints"),
        }

    @staticmethod
    def _save_seed(seed_dir, result):
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        confusion = result["confusion_matrix"]
        (seed_dir / "confusion_matrix.json").write_text(json.dumps(confusion, indent=2) + "\n", encoding="utf-8")

        lines = []
        for split, matrix in confusion.items():
            lines.extend((f"[{split}]", "rows=true, cols=pred"))
            if matrix is None:
                lines.append("unavailable")
            else:
                lines.extend(" ".join(str(value) for value in row) for row in matrix)
            lines.append("")
        (seed_dir / "confusion_matrix.txt").write_text("\n".join(lines), encoding="utf-8")

    def _save_summary(self, run_dir, run_id, task):
        summary = RunSummary.build(run_dir, run_id, self.seeds)
        summary.update(name=self.plan["name"], version=project_version(self.project_root), seeds=self.seeds)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        RunSummary.write_done_marker(run_dir, summary, task)

        self._log(run_dir, "experiment complete")
        print(f"saved experiment: {run_dir}")

    @staticmethod
    def _log(run_dir, message):
        with (run_dir / "logs" / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")
