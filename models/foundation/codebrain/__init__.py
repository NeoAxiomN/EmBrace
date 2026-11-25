"""CodeBrain EEG foundation model.

Upstream Attribution:
    Paper:      CodeBrain: Bridging Decoupled Tokenizer and Multi-Scale Architecture
                for EEG Foundation Model
    Authors:    Jingying Ma, Feng Wu, Qika Lin, Yucheng Xing, Chenyu Liu,
                Ziyu Jia, Mengling Feng
    Venue:      ICLR 2026
    ArXiv:      https://arxiv.org/abs/2506.09110
    Repository: https://github.com/jingyingma01/CodeBrain
    License:    Apache-2.0 License

Notes:
    Core backbone modules under ``core/`` (SSSM and SGConv) are adapted from the
    official CodeBrain implementation. ``builder.py`` integrates the backbone with
    EmBrace's ``BaseEEGFoundationModel`` interface.
"""

from models.foundation.codebrain.builder import CodeBrain

__all__ = ["CodeBrain"]
