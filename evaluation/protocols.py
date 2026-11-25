# evaluation/protocols.py

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.batches import average_extras, collect_extras, move_to_device


class ClassificationEvaluator:
    def __init__(self, model, objective, runtime, config, metrics):
        self.model = model
        self.objective = objective
        self.runtime = runtime
        self.config = config
        self.metrics = metrics
        self.device = runtime.device
        self.num_classes = int(config.get("num_classes", 0)) or None
        self._last_confusion_matrix = None

    def _model(self):
        return self.model.module if hasattr(self.model, "module") else self.model

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, split: str) -> dict[str, float]:
        loader = self.runtime.prepare_eval_loader(loader)
        self.model.eval()

        predictions, targets = [], []
        auxiliary_predictions: dict[str, list[Tensor]] = {}
        extras: dict[str, float] = {}
        batches = 0
        extra_weight = 0.0

        progress = tqdm(loader, desc=split, disable=not self.runtime.is_primary, leave=False)

        for raw_batch in progress:
            batch = move_to_device(raw_batch, self.device)

            evaluate = getattr(self.objective, "evaluate", None)
            if callable(evaluate):
                output = evaluate(self._model(), batch)
                batch_predictions = output.predictions
                batch_targets = output.targets
                if batch_predictions is None or batch_targets is None:
                    raise ValueError("objective evaluation must return predictions and targets")

                batch_extras = {}
                collect_extras(batch_extras, output.extras)
                weight = float(output.extra_weight)
                collect_extras(extras, {name: value * weight for name, value in batch_extras.items()})
                extra_weight += weight

                for name, values in output.auxiliary_predictions.items():
                    auxiliary_predictions.setdefault(name, []).append(values.detach().cpu())
            else:
                batch_predictions, batch_targets = self.objective.predict(self._model(), batch)

            predictions.append(batch_predictions.detach().cpu())
            targets.append(batch_targets.detach().cpu())
            batches += 1

        if not predictions:
            raise ValueError("evaluation loader is empty")

        predictions = torch.cat(predictions)
        targets = torch.cat(targets)

        gathered = self.runtime.gather_object(
            {
                "predictions": predictions,
                "targets": targets,
                "auxiliary_predictions": {name: torch.cat(values) for name, values in auxiliary_predictions.items()},
                "extras": extras,
                "batches": batches,
                "extra_weight": extra_weight,
            }
        )

        if self.runtime.is_primary:
            predictions = torch.cat([item["predictions"] for item in gathered])
            targets = torch.cat([item["targets"] for item in gathered])
            result = self.metrics.compute(predictions, targets)
            auxiliary_names = set().union(*(item["auxiliary_predictions"] for item in gathered))

            for name in auxiliary_names:
                auxiliary = torch.cat(
                    [item["auxiliary_predictions"][name] for item in gathered if name in item["auxiliary_predictions"]]
                )
                result.update(
                    {f"{name}_{metric}": value for metric, value in self.metrics.compute(auxiliary, targets).items()}
                )

            total_weight = sum(item["extra_weight"] for item in gathered)
            total_extras = {}

            for item in gathered:
                collect_extras(total_extras, item["extras"])

            result.update(average_extras(total_extras, total_weight))
            self._last_confusion_matrix = self.metrics.confusion_matrix(predictions, targets, self.num_classes)
            self._last_validation = result
        else:
            result = None

        if self.runtime.enabled:
            result, self._last_confusion_matrix = self.runtime.broadcast((result, self._last_confusion_matrix))
            self._last_validation = result

        return result


class LossEvaluator:
    def __init__(self, model, objective, runtime, config, metrics=None):
        self.model = model
        self.objective = objective
        self.runtime = runtime
        self._last_confusion_matrix = None

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, split: str) -> dict[str, float]:
        loader = self.runtime.prepare_eval_loader(loader)
        model = self.model.module if hasattr(self.model, "module") else self.model
        model.eval()

        total = 0.0
        samples = 0

        evaluate = getattr(self.objective, "evaluate", self.objective)

        for raw_batch in loader:
            batch = move_to_device(raw_batch, self.runtime.device)
            output = evaluate(model, batch)
            inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
            count = len(inputs)
            total += float(output.loss) * count
            samples += count

        gathered = self.runtime.gather_object((total, samples))
        result = None

        if self.runtime.is_primary:
            count = sum(item[1] for item in gathered)
            if count:
                result = {"loss": sum(item[0] for item in gathered) / count}

        result = self.runtime.broadcast(result)
        if result is None:
            raise ValueError("evaluation loader is empty")

        return result
