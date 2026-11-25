# models/foundation/labram/builder.py

import torch
import torch.nn as nn

import models.heads.downstream as head
from models.foundation.efm import BaseEEGFoundationModel
from models.foundation.labram.core import get_labram as Backbone


class LaBraM(BaseEEGFoundationModel):
    def __init__(self, dataset, num_classes, dropout, use_pretrained_weights, foundation_dir, *, with_head=True):
        self.dataset = dataset

        backbone = Backbone(
            dataset=dataset, num_classes=num_classes if with_head else 0,
            use_pretrained_weights=use_pretrained_weights,
            foundation_dir=foundation_dir, drop_path_rate=dropout,
        )

        if not with_head:
            classifier = nn.Identity()
        elif dataset in ["isruc-s1", "isruc-s3"]:
            classifier = head.head_for_isruc(num_classes, dropout)
        else:
            classifier = backbone.head

        super(LaBraM, self).__init__(backbone=backbone, classifier=classifier)

    def forward_features(self, x, input_chans=None, **kwargs):
        feats = self.backbone.forward_features(
            x, input_chans=input_chans,
            return_all_tokens=True if self.dataset in ["isruc-s1", "isruc-s3"] else False,
        )
        return feats
