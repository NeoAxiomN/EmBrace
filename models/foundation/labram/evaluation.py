# models/foundation/labram/evaluation.py

import torch

from evaluation.protocols import ClassificationEvaluator


class LaBraMEvaluator(ClassificationEvaluator):
    def evaluate(self, loader, split: str) -> dict[str, float]:
        amp = bool(self.config.get("amp", False)) and self.device.type == "cuda"
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=amp
        ):
            return super().evaluate(loader, split)
