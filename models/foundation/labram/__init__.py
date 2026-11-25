"""LaBraM EEG foundation model.

Upstream Attribution:
    Paper:      Large Brain Model for Learning Generic Representations with
                Tremendous EEG Data in BCI
    Authors:    Wei-Bang Jiang, Li-Ming Zhao, Bao-Liang Lu
    Venue:      ICLR 2024 (Spotlight)
    ArXiv:      https://arxiv.org/abs/2405.18765
    Repository: https://github.com/935963004/LaBraM
    License:    MIT License

Notes:
    Core backbone modules under ``core/`` are adapted from the official LaBraM
    implementation (which builds upon BEiT-v2, timm, DeiT, and DINO).
    ``builder.py``, ``optim.py``, ``training.py``, and ``evaluation.py`` integrate
    the backbone with EmBrace's training and evaluation pipeline.
"""

from models.foundation.labram.builder import LaBraM

__all__ = ["LaBraM"]
