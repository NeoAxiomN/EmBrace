# evaluation/classification.py

from collections.abc import Iterable

from sklearn.metrics import auc, cohen_kappa_score, confusion_matrix, f1_score, precision_recall_curve, roc_auc_score
import torch
from torch import Tensor


def _balanced_accuracy(y_true, y_pred) -> float:
    labels = sorted(set(y_true.tolist()))
    recalls = [(y_pred[y_true == label] == label).mean() for label in labels]

    return float(sum(recalls) / len(recalls))


class MulticlassMetrics:
    def compute(self, logits: Tensor, labels: Tensor) -> dict[str, float]:
        predictions = logits.argmax(dim=-1)
        y_true = labels.detach().cpu().reshape(-1).numpy()
        y_pred = predictions.detach().cpu().reshape(-1).numpy()

        return {
            "bacc": _balanced_accuracy(y_true, y_pred),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "kappa": float(cohen_kappa_score(y_true, y_pred)),
        }

    def confusion_matrix(self, logits: Tensor, labels: Tensor, num_classes: int | None = None) -> list[list[int]]:
        predictions = logits.argmax(dim=-1)
        y_true = labels.detach().cpu().reshape(-1).numpy()
        y_pred = predictions.detach().cpu().reshape(-1).numpy()

        class_labels = None
        if num_classes is not None:
            class_labels = list(range(num_classes))

        return confusion_matrix(y_true, y_pred, labels=class_labels).tolist()


class BinaryMetrics:
    def compute(self, logits: Tensor, labels: Tensor) -> dict[str, float]:
        probabilities = self._probabilities(logits)
        y_true = labels.detach().cpu().reshape(-1).numpy()

        predictions = probabilities >= 0.5
        precision, recall, _ = precision_recall_curve(y_true, probabilities, pos_label=1)

        return {
            "bacc": _balanced_accuracy(y_true, predictions),
            "aucpr": float(auc(recall, precision)),
            "auroc": float(roc_auc_score(y_true, probabilities)),
        }

    def confusion_matrix(self, logits: Tensor, labels: Tensor) -> list[list[int]]:
        probabilities = torch.sigmoid(self._binary_logits(logits)).detach().cpu()
        predictions = (probabilities >= 0.5).long().numpy()
        y_true = labels.detach().cpu().reshape(-1).numpy()

        return confusion_matrix(y_true, predictions, labels=[0, 1]).tolist()

    def _probabilities(self, logits: Tensor):
        return torch.sigmoid(self._binary_logits(logits)).detach().cpu().reshape(-1).numpy()

    @staticmethod
    def _binary_logits(logits: Tensor) -> Tensor:
        if logits.ndim > 1 and logits.shape[-1] == 2:
            return logits[..., 1]

        return logits.squeeze(-1)


class ClassificationMetrics:
    default_selection = {"multiclass": "kappa", "binary": "auroc"}
    supported_selection = {"multiclass": {"bacc", "weighted_f1", "kappa"}, "binary": {"bacc", "aucpr", "auroc"}}

    def __init__(self, task: str = "multiclass"):
        if task not in self.default_selection:
            raise ValueError(f"unsupported classification task: {task!r}")

        self.task = task
        self.metric = MulticlassMetrics() if task == "multiclass" else BinaryMetrics()

    @classmethod
    def resolve_selection_metric(cls, task: str, metric: str | None) -> str:
        if task not in cls.default_selection:
            raise ValueError(f"unsupported classification task: {task!r}")

        selected = cls.default_selection[task] if metric is None else metric
        if selected not in cls.supported_selection[task]:
            raise ValueError(f"unsupported selection metric for {task}: {selected!r}")

        return selected

    def compute(self, logits: Tensor, labels: Tensor) -> dict[str, float]:
        return self.metric.compute(logits, labels)

    def confusion_matrix(self, logits: Tensor, labels: Tensor, num_classes: int | None = None) -> list[list[int]]:
        if isinstance(self.metric, MulticlassMetrics):
            return self.metric.confusion_matrix(logits, labels, num_classes)

        if isinstance(self.metric, BinaryMetrics):
            return self.metric.confusion_matrix(logits, labels)

        raise TypeError("confusion matrix requires classification metrics")


class MetricCollection:
    def __init__(self, metrics: Iterable[object] | None = None, task: str = "multiclass"):
        self.metrics = tuple(metrics) if metrics is not None else (ClassificationMetrics(task),)
        if not self.metrics:
            raise ValueError("at least one metric is required")

    def compute(self, predictions: Tensor, targets: Tensor) -> dict[str, float]:
        result = {}

        for metric in self.metrics:
            if isinstance(metric, (ClassificationMetrics, MulticlassMetrics, BinaryMetrics)):
                result.update(metric.compute(predictions, targets))
            else:
                result[str(metric.name)] = float(metric(predictions, targets))

        return result

    def confusion_matrix(self, predictions: Tensor, targets: Tensor, num_classes: int | None = None) -> list[list[int]]:
        for metric in self.metrics:
            if isinstance(metric, ClassificationMetrics):
                return metric.confusion_matrix(predictions, targets, num_classes)

            if isinstance(metric, MulticlassMetrics):
                return metric.confusion_matrix(predictions, targets, num_classes)

            if isinstance(metric, BinaryMetrics):
                return metric.confusion_matrix(predictions, targets)

        raise TypeError("confusion matrix requires classification metrics")
