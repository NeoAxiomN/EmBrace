"""CSBrain EEG foundation model.

Upstream Attribution:
    Paper:      CSBrain: A Cross-scale Spatiotemporal Brain Foundation Model
                for EEG Decoding
    Authors:    Yuchen Zhou, Jiamin Wu, Zichen Ren, Zhouheng Yao, Weiheng Lu,
                Kunyu Peng, Qihao Zheng, Chunfeng Song, Wanli Ouyang, Chao Gou
    Venue:      NeurIPS 2025 (Spotlight)
    ArXiv:      https://arxiv.org/abs/2506.23075
    Repository: https://github.com/yuchen2199/CSBrain
    License:    Refer to the upstream repository for licensing terms.

Notes:
    Core backbone modules under ``core/`` are adapted from the official CSBrain
    implementation. ``builder.py``, ``utils.py``, and ``config.yaml`` integrate
    the backbone with EmBrace's ``BaseEEGFoundationModel`` interface.
"""

from models.foundation.csbrain.builder import CSBrain

__all__ = ["CSBrain"]
