# methods/embrace/training/objective.py

import torch
from torch.nn import functional as F

from criterion import LossOutput


def binary_logits(logits, labels):
    if logits.ndim == labels.ndim + 1 and logits.shape[-1] == 2:
        return logits[..., 1] - logits[..., 0]
    if logits.numel() == labels.numel():
        return logits.reshape_as(labels)
    raise ValueError(f"binary EmBrace expects one or two logits per label, got {tuple(logits.shape)}")


class EmBraceObjective:
    def __init__(self, task, weight_ce=0.6, weight_emb=0.4, weight_attn=0.4, label_smoothing=0.0):
        if not 0 <= label_smoothing <= 1:
            raise ValueError("label_smoothing must be in [0, 1]")

        self.task = task
        self.weights = weight_ce, weight_emb, weight_attn
        self.label_smoothing = float(label_smoothing)

    def optimizer_groups(self, model, config):
        if isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
            model = model.module

        lr = float(config.get("learning_rate", 1e-4))
        if not config.get("multi_lr", False):
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            if not parameters:
                raise ValueError("model has no trainable parameters")
            return [{"params": parameters, "lr": lr}]

        target = model.model_target
        classifier_ids = {id(parameter) for parameter in target.classifier.parameters()}
        backbone_ids = {id(parameter) for parameter in target.backbone.parameters()}
        classifier_lr = float(config.get("classifier_learning_rate", lr))
        rates = {
            "target_backbone": lr, "target_classifier": classifier_lr,
            "fusion": float(config.get("fusion_learning_rate", classifier_lr)),
        }
        groups = {name: [] for name in rates}

        for parameter in model.parameters():
            if not parameter.requires_grad:
                continue

            # LaBraM exposes the same head through both classifier and backbone.head.
            if id(parameter) in classifier_ids:
                name = "target_classifier"
            elif id(parameter) in backbone_ids:
                name = "target_backbone"
            else:
                name = "fusion"
            groups[name].append(parameter)

        result = [
            {"params": parameters, "lr": rates[name], "name": name}
            for name, parameters in groups.items() if parameters
        ]
        if not result:
            raise ValueError("model has no trainable parameters")

        return result

    def supervised(self, logits, labels):
        if self.task == "binary":
            logits = binary_logits(logits, labels)
            return F.binary_cross_entropy_with_logits(logits, labels.float()), logits
        return F.cross_entropy(logits, labels.long(), label_smoothing=self.label_smoothing), logits

    def __call__(self, model, batch):
        if len(batch) not in (2, 3):
            raise ValueError("EmBrace batches must contain inputs, labels and optional meta features")

        inputs, labels = batch[:2]
        output = model(inputs.float(), batch[2].float() if len(batch) == 3 else None)

        ce, logits = self.supervised(output["logits"], labels)
        embedding = F.mse_loss(output["t_emb"], output["k_emb"])
        attention = F.mse_loss(output["t_attn"], output["k_attn"])
        loss = self.weights[0] * ce + self.weights[1] * embedding + self.weights[2] * attention

        return LossOutput(loss=loss, predictions=logits, targets=labels, extras={
            "ce": float(ce.detach()), "embedding": float(embedding.detach()), "attention": float(attention.detach()),
        })

    @torch.no_grad()
    def evaluate(self, model, batch):
        inputs, labels = batch[:2]
        output = model(inputs.float())
        loss, logits = self.supervised(output["logits"], labels)

        return LossOutput(loss=loss, predictions=logits, targets=labels)
