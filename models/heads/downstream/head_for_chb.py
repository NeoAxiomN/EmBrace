# models/heads/downstream/head_for_chb.py

import torch.nn as nn
from einops.layers.torch import Rearrange


class head_for_chb(nn.Module):
    def __init__(self, num_classes, dropout):
        super(head_for_chb, self).__init__()
        self.classifier = nn.Sequential(
            Rearrange("b c s d -> b (c s d)"),
            nn.Linear(16 * 10 * 200, 10 * 200),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(10 * 200, 200),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(200, 1),
            Rearrange("b 1 -> (b 1)"),
        )

    def forward(self, feats):
        return self.classifier(feats)
