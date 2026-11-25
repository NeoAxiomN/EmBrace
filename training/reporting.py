# training/reporting.py

import torch


class TrainingReporter:
    train_detail_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    validation_detail_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    auxiliary_metric_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    test_detail_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __init__(self, config):
        self.config = config
        name = config.get("adaptation_name", "")
        label = {"finetune": "Finetune", "from_scratch": "From Scratch"}.get(name, name)
        self._epoch_prefix = f"[{label}]" if label else ""

    def progress_postfix(self, loss: float, train_details: dict[str, float]) -> dict[str, str]:
        postfix = {"loss": f"{loss:.5f}"}
        for _, names in self.train_detail_groups:
            for name in names:
                if name in train_details:
                    postfix[name] = f"{train_details[name]:.5f}"
        return postfix

    def _print_training_epoch(self, epoch, epochs, loss, best_loss, elapsed, optimizer, train_details):
        print(f"\n{self._epoch_prefix}[Epoch {epoch:03d}/{epochs:03d}]")
        rows = [("train loss", f"loss={loss:.5f}")]

        if self.config.get("checkpoint_selection") == "last":
            rows.append(("checkpoint", f"latest epoch={epoch}"))
        else:
            rows[0] = ("train loss", f"loss={loss:.5f}, best={best_loss:.5f}")

        for label, names in self.train_detail_groups:
            details = self._format_details(train_details, names)
            if details:
                rows.append((label, details))

        rows.append(("optimizer", f"lr={optimizer.param_groups[0]['lr']:.6g}"))
        rows.append(("elapsed", f"{elapsed:.1f}s"))
        width = max(len(label) for label, _ in rows)

        for label, details in rows:
            print(f"  {label:<{width}} | {details}")

    def _print_epoch(
            self, epoch: int, epochs: int, train_loss: float, validation: dict[str, float],
            selection_metric: str, score: float, best_epoch: int, best_score: float, stale_epochs: int,
            elapsed: float, optimizer: torch.optim.Optimizer, train_details: dict[str, float]):
        metric_names = self._metric_names()
        metrics = ", ".join(f"{name}={validation[name]:.5f}" for name in metric_names if name in validation)
        status = "improved" if best_epoch == epoch else f"no change ({stale_epochs})"

        print(f"\n{self._epoch_prefix}[Epoch {epoch:03d}/{epochs:03d}]")
        for label, names in self.train_detail_groups:
            self._print_details(label, train_details, names)

        for label, names in self.validation_detail_groups:
            self._print_details(label, validation, names)

        print(f"  validation metrics | {metrics}")

        for label, names in self.auxiliary_metric_groups:
            self._print_details(label, validation, names)

        print(f"  optimizer  | lr={optimizer.param_groups[0]['lr']:.6g}")
        print(f"  elapsed    | {elapsed:.1f}s")
        if self.config.get("checkpoint_selection") == "last":
            print(f"  checkpoint | latest epoch={epoch}")
        else:
            print(f"  selection  | {selection_metric}={score:.5f}, best={best_score:.5f} ({status})")

    def _print_test(self, metrics: dict[str, float], confusion_matrix: list[list[int]] | None):
        grouped_names = {name for _, names in self.test_detail_groups for name in names}
        details = ", ".join(f"{name}={value:.5f}" for name, value in metrics.items() if name not in grouped_names)

        print("\n***************************Test************************")
        print("***************************Test results************************")
        print(f"  metrics     | {details}")
        for label, names in self.test_detail_groups:
            self._print_details(label, metrics, names)

        self._print_confusion_matrix("confusion matrix", confusion_matrix)

    @staticmethod
    def _print_confusion_matrix(name: str, matrix: list[list[int]] | None):
        print(f"  {name}:")

        if matrix is None:
            print("    unavailable")
            return

        print("    rows=true, cols=pred")

        for row in matrix:
            print("    " + " ".join(f"{value:6d}" for value in row))

    def _metric_names(self) -> tuple[str, ...]:
        task = str(self.config.get("task", "multiclass"))
        if task == "binary":
            return "bacc", "aucpr", "auroc"

        if task == "multiclass":
            return "bacc", "weighted_f1", "kappa"

        raise ValueError(f"unsupported classification task: {task!r}")

    @staticmethod
    def _format_details(values: dict[str, float], names: tuple[str, ...]) -> str:
        return ", ".join(f"{name}={values[name]:.5f}" for name in names if name in values)

    @classmethod
    def _print_details(cls, name: str, values: dict[str, float], names: tuple[str, ...]):
        details = cls._format_details(values, names)
        if details:
            print(f"  {name:<12} | {details}")
