# adaptation/finetune.py

from torch import nn

from adaptation.base import Adaptation


class Finetune(Adaptation):
    name = "finetune"

    def prepare(self, model: nn.Module) -> dict[str, object]:
        for parameter in model.parameters():
            parameter.requires_grad = True
        return {"name": self.name}


class FromScratch(Finetune):
    name = "from_scratch"
    load_pretrained = False
