# training/engine.py

from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation.classification import ClassificationMetrics, MetricCollection
from evaluation.protocols import ClassificationEvaluator
from runtime.distributed import DistributedRuntime
from training.batches import average_extras, collect_extras, move_to_device
from training.checkpoint import capture_rng_state, load_training_state, restore_rng_state, save_training_state
from training.optim import OptimizerFactory
from training.reporting import TrainingReporter
from training.steps import ObjectiveTrainingStep, TrainingStep


class Engine:
    def __init__(
            self, model: nn.Module, objective, *,
            runtime: DistributedRuntime, config: dict[str, Any],
            metrics: MetricCollection | None = None, gradient_modifier=None,
            training_step: TrainingStep | None = None, evaluator_class=ClassificationEvaluator,
            optimizer_factory_class=OptimizerFactory, reporter_class=TrainingReporter,
            training_mode: Callable[[nn.Module], None] | None = None,
            epoch_callback: Callable[[nn.Module, int], None] | None = None):
        self.runtime = runtime
        self.device = runtime.device
        self.model = model.to(self.device)
        self.model = runtime.wrap_model(self.model)

        self.objective = objective
        self.config = config
        self.metrics = metrics or MetricCollection()
        self.gradient_modifier = gradient_modifier
        self.training_mode = training_mode
        self.epoch_callback = epoch_callback

        self.training_step = training_step or ObjectiveTrainingStep()
        self.optimizer_factory = optimizer_factory_class(self.model, self.objective, self.config)
        self.evaluator = evaluator_class(self.model, self.objective, runtime, config, self.metrics)
        self.reporter = reporter_class(config)

        self.num_classes = int(config.get("num_classes", 0)) or None
        self._last_confusion_matrix: list[list[int]] | None = None

    def fit(
            self, loaders: dict[str, DataLoader],
            checkpoint_path: str | Path | None = None, *,
            restore_last: bool = False) -> dict[str, Any] | None:
        train_only = set(loaders) == {"train"}
        missing = {"train", "val", "test"} - set(loaders) if not train_only else set()
        if missing:
            raise ValueError(f"loaders missing splits: {sorted(missing)}")

        train_loader = self.runtime.prepare_loader(loaders["train"], int(self.config["seed"]))
        optimizer = self._optimizer()
        epochs = int(self.config.get("epochs", 1))
        scheduler = self._scheduler(optimizer, epochs, len(train_loader))

        checkpoint_selection = self.config.get("checkpoint_selection", "best")
        if checkpoint_selection not in {"best", "last"}:
            raise ValueError("checkpoint_selection must be 'best' or 'last'")

        keep_last = checkpoint_selection == "last"
        patience = None if keep_last else self.config.get("patience")
        selection_metric = "train_loss" if train_only else self.config.get("selection_metric")

        if not train_only and isinstance(self.evaluator, ClassificationEvaluator):
            selection_metric = ClassificationMetrics.resolve_selection_metric(
                str(self.config.get("task", "multiclass")), selection_metric)

        if selection_metric is None:
            raise ValueError("a custom evaluator requires selection_metric")

        direction = "min" if train_only else str(self.config.get("selection_direction", "max"))
        if direction not in {"min", "max"}:
            raise ValueError(f"unsupported selection direction: {direction!r}")

        history: list[dict[str, Any]] = []
        best_score = float("-inf") if direction == "max" else float("inf")
        best_epoch = 0
        best_state = None
        best_validation = None
        best_validation_cm = None
        stale_epochs = 0

        start_epoch = 1
        resume_path = self.config.get("resume")
        if resume_path:
            progress, rng = load_training_state(
                str(resume_path).format(seed=self.config["seed"]), self._model(),
                optimizer, scheduler, rank=self.runtime.rank, world_size=self.runtime.world_size)
            if progress["selection_metric"] != selection_metric or progress["selection_direction"] != direction:
                raise ValueError("resume selection metric and direction must match")

            start_epoch = progress["epoch"] + 1
            history = progress["history"]
            best_score = progress["best_score"]
            best_epoch = progress["best_epoch"]
            best_state = None if keep_last else progress["best_state"]
            best_validation = progress["best_validation"]
            best_validation_cm = progress["best_validation_cm"]
            stale_epochs = progress["stale_epochs"]

            if rng.get("loader") is not None and train_loader.generator is not None:
                train_loader.generator.set_state(rng["loader"])

            restore_rng_state(rng)

        state_path = self.config.get("training_state_path")
        if self.config.get("save_training_state", False) and state_path is None:
            if checkpoint_path is None:
                raise ValueError("save_training_state requires checkpoint_path or training_state_path")

            state_path = Path(checkpoint_path).parent / "last-state.pt"

        for epoch in range(start_epoch, epochs + 1):
            started = perf_counter()
            self.model.train()
            if self.training_mode is not None:
                self.training_mode(self._model())

            sampler = getattr(train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            loss_sum = 0.0
            batches = 0
            train_extras: dict[str, float] = {}
            progress = tqdm(
                train_loader, desc=f"Epoch {epoch:03d}/{epochs:03d} train",
                disable=not self.runtime.is_primary, leave=False
            )

            for raw_batch in progress:
                batch = move_to_device(raw_batch, self.device)
                output = self.training_step.run(
                    self.model, self.objective,
                    batch, optimizer, config=self.config,
                    gradient_modifier=self.gradient_modifier,
                    scheduler=scheduler
                )

                loss_sum += float(output.loss.detach().item())
                collect_extras(train_extras, output.extras)
                batches += 1

                if self.runtime.is_primary:
                    progress.set_postfix(
                        self.reporter.progress_postfix(loss_sum / batches, average_extras(train_extras, batches)),
                        refresh=False,
                    )

            if batches == 0:
                raise ValueError("training loader is empty")

            if train_only:
                totals = self.runtime.gather_object((loss_sum, batches, train_extras))
                loss_sum = sum(item[0] for item in totals)
                batches = sum(item[1] for item in totals)
                train_extras = {}

                for _, _, extras in totals:
                    collect_extras(train_extras, extras)
                validation = None
            else:
                validation = self._evaluate(loaders["val"], "Validation")

            if self.runtime.is_primary:
                score = loss_sum / batches if train_only else float(validation[selection_metric])
                train_details = average_extras(train_extras, batches)
                row = {"epoch": epoch, "train_loss": loss_sum / batches, "train_details": train_details,
                    **(validation or {})}
                history.append(row)

                improved = score > best_score if direction == "max" else score < best_score
                if keep_last or improved:
                    best_score = score
                    best_epoch = epoch
                    best_validation = dict(validation) if validation is not None else None
                    best_validation_cm = self._last_confusion_matrix
                    best_state = None if keep_last else {
                        key: value.detach().cpu().clone()
                        for key, value in self._model().state_dict().items()
                    }
                    stale_epochs = 0
                else:
                    stale_epochs += 1

                if train_only:
                    self.reporter._print_training_epoch(
                        epoch, epochs, score, best_score,
                        perf_counter() - started, optimizer, train_details
                    )
                else:
                    self.reporter._print_epoch(
                        epoch, epochs, loss_sum / batches, validation,
                        selection_metric, score,
                        best_epoch, best_score, stale_epochs,
                        perf_counter() - started, optimizer, train_details
                    )

                if self.config.get("save_every_epoch", False):
                    epoch_dir = Path(self.config["epoch_checkpoint_dir"])
                    epoch_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(self._model().state_dict(), epoch_dir / f"epoch_{epoch:03d}.pth")

            status = self.runtime.broadcast((best_epoch, best_score, stale_epochs))
            best_epoch, best_score, stale_epochs = status

            error = None
            if self.runtime.is_primary:
                try:
                    if keep_last and checkpoint_path is not None:
                        path = Path(checkpoint_path)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        temporary = path.with_suffix(path.suffix + ".tmp")
                        torch.save(self._model().state_dict(), temporary)
                        temporary.replace(path)

                    if self.epoch_callback is not None:
                        self.epoch_callback(self._model(), epoch)
                except Exception as exc:
                    error = f"failed to save epoch checkpoint: {type(exc).__name__}: {exc}"

            error = self.runtime.broadcast(error)
            if error is not None:
                raise RuntimeError(error)

            if state_path is not None:
                rng = capture_rng_state()
                rng["loader"] = train_loader.generator.get_state() if train_loader.generator is not None else None
                rng_states = self.runtime.gather_object(rng)
                error = None

                if self.runtime.is_primary:
                    try:
                        save_training_state(
                            str(state_path).format(seed=self.config["seed"]),
                            self._model(),
                            optimizer,
                            scheduler,
                            progress={
                                "epoch": epoch,
                                "history": history,
                                "best_score": best_score,
                                "best_epoch": best_epoch,
                                "best_state": best_state,
                                "best_validation": best_validation,
                                "best_validation_cm": best_validation_cm,
                                "stale_epochs": stale_epochs,
                                "selection_metric": selection_metric,
                                "selection_direction": direction,
                            },
                            rng_states=rng_states,
                        )
                    except Exception as exc:
                        error = f"failed to save training state: {type(exc).__name__}: {exc}"

                error = self.runtime.broadcast(error)
                if error is not None:
                    raise RuntimeError(error)

            if patience is not None and stale_epochs >= int(patience):
                break

        last_state = None
        if restore_last and not keep_last and self.runtime.is_primary:
            # Capture the state reached at the end of the stage before restoring its
            # validation-best state for the stage's own test report.
            last_state = {
                key: value.detach().cpu().clone()
                for key, value in self._model().state_dict().items()
            }

        if self.runtime.is_primary and not keep_last:
            if best_state is None:
                raise RuntimeError("no model selection result was produced")

            self._model().load_state_dict(best_state)

        self.runtime.broadcast_model(self._model())

        test = None if train_only else self._evaluate(loaders["test"], "Test")
        test_cm = self._last_confusion_matrix

        result = None
        error = None
        if self.runtime.is_primary:
            try:
                if not train_only:
                    self.reporter._print_test(test, test_cm)

                if checkpoint_path is not None and (not keep_last or start_epoch > epochs):
                    path = Path(checkpoint_path)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(path.suffix + ".tmp")
                    torch.save(self._model().state_dict(), temporary)
                    temporary.replace(path)

                epoch_result = {"epoch": history[-1]["epoch"]} if keep_last else {"best_epoch": best_epoch}
                if train_only:
                    row = history[-1] if keep_last else history[best_epoch - 1]
                    train = {"loss": row["train_loss"], **row["train_details"]}
                    result = {"metrics": {"train": train}, **epoch_result, "train": train, "history": history}
                else:
                    result = {
                        "metrics": {"validation": best_validation, "test": test},
                        **epoch_result,
                        "validation": best_validation,
                        "test": test,
                        "confusion_matrix": {"validation": best_validation_cm, "test": test_cm},
                        "history": history,
                    }
            except Exception as exc:
                error = f"failed to finalize training: {type(exc).__name__}: {exc}"

        error = self.runtime.broadcast(error)
        if last_state is not None:
            self._model().load_state_dict(last_state)
        if restore_last:
            self.runtime.broadcast_model(self._model())
        if error is not None:
            raise RuntimeError(error)

        return result

    def _evaluate(self, loader: DataLoader, split: str) -> dict[str, float]:
        result = self.evaluator.evaluate(loader, split)
        self._last_confusion_matrix = self.evaluator._last_confusion_matrix

        return result

    def _model(self) -> nn.Module:
        return self.model.module if hasattr(self.model, "module") else self.model

    # Compatibility hooks retained for callers that used the old private
    # helpers while the implementation now lives in dedicated collaborators.
    def _optimizer(self) -> torch.optim.Optimizer:
        return self.optimizer_factory.create_optimizer()

    def _scheduler(self, optimizer: torch.optim.Optimizer, epochs: int, steps_per_epoch: int):
        return self.optimizer_factory.create_scheduler(optimizer, epochs, steps_per_epoch)
