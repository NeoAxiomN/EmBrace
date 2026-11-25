"""CBraMod EEG foundation model.

Upstream Attribution:
    Paper:      CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding
    Authors:    Jiquan Wang, Sha Zhao, Zhiling Luo, Yangxuan Zhou, Haiteng Jiang,
                Shijian Li, Tao Li, Gang Pan
    Venue:      ICLR 2025
    ArXiv:      https://arxiv.org/abs/2412.07236
    Repository: https://github.com/wjq-learning/CBraMod
    License:    MIT License

Notes:
    Core backbone modules under ``core/`` are adapted from the official CBraMod
    implementation. ``builder.py`` integrates the backbone with EmBrace's
    ``BaseEEGFoundationModel`` interface.
"""

from models.foundation.cbramod.builder import CBraMod

__all__ = ["CBraMod"]
