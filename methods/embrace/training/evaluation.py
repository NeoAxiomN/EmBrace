# methods/embrace/training/evaluation.py

import torch
from tqdm import tqdm

from training.batches import move_to_device
from training.reporting import TrainingReporter


class EmBraceEvaluator:
    def __init__(self, model, objective, runtime, config, metrics):
        self.model, self.objective, self.runtime = model, objective, runtime
        self.config, self.metrics = config, metrics
        self._last_confusion_matrix = None

    @torch.no_grad()
    def evaluate(self, loader, split):
        loader = self.runtime.prepare_eval_loader(loader)
        self.runtime.broadcast_model(self.model)
        model = self.model.module if hasattr(self.model, "module") else self.model
        model.eval()

        predictions, labels = [], []
        total_loss, count = 0.0, 0
        progress = tqdm(loader, desc=split, disable=not self.runtime.is_primary, leave=False)
        amp = bool(self.config.get("amp", False)) and self.runtime.device.type == "cuda"

        for batch in progress:
            with torch.autocast(device_type=self.runtime.device.type, dtype=torch.float16, enabled=amp):
                output = self.objective.evaluate(model, move_to_device(batch, self.runtime.device))
            predictions.append(output.predictions.detach().cpu())
            labels.append(output.targets.detach().cpu())

            size = output.targets.numel()
            total_loss += float(output.loss) * size
            count += size

        payload = {
            "predictions": torch.cat(predictions) if predictions else None,
            "labels": torch.cat(labels) if labels else None, "loss": total_loss, "count": count
        }
        shards = self.runtime.gather_object(payload)
        nonempty = [shard for shard in shards if shard["count"]]
        if not nonempty:
            raise ValueError("evaluation loader is empty")

        result, confusion = None, None
        if self.runtime.is_primary:
            logits = torch.cat([shard["predictions"] for shard in nonempty])
            targets = torch.cat([shard["labels"] for shard in nonempty])
            result = self.metrics.compute(logits, targets)
            predicted = (logits >= 0).long() if self.objective.task == "binary" else logits.argmax(-1)
            result["accuracy"] = float((predicted.reshape(-1) == targets.reshape(-1)).float().mean())
            result["loss"] = sum(shard["loss"] for shard in shards) / sum(shard["count"] for shard in shards)
            confusion = self.metrics.confusion_matrix(logits, targets, int(self.config["num_classes"]))

        result, self._last_confusion_matrix = self.runtime.broadcast((result, confusion))
        self._last_validation = result
        return result


class EmBraceReporter(TrainingReporter):
    train_detail_groups = (("EmBrace loss", ("ce", "embedding", "attention")),)

    def _print_test(self, metrics: dict[str, float], confusion_matrix: list[list[int]] | None):
        displayed_metrics = {name: value for name, value in metrics.items() if name != "accuracy"}
        super()._print_test(displayed_metrics, confusion_matrix)
