# methods/embrace/models/components.py

import math

import torch
import torch.nn as nn
import torch.nn.functional as functional
from einops import rearrange


class Bridge(nn.Module):
    def __init__(self, input_dim, output_dim, bridge_type="mlp", norm=False, do_normalize=False):
        super().__init__()

        self.do_normalize = do_normalize
        builders = {
            "mlp": lambda: nn.Sequential(
                nn.Linear(input_dim, input_dim * 2),
                nn.LayerNorm(input_dim * 2),
                nn.GELU(),
                nn.Linear(input_dim * 2, output_dim),
            ),
            "linear": lambda: nn.Linear(input_dim, output_dim),
            "identity": lambda: nn.Identity(),
        }
        if bridge_type not in builders:
            raise ValueError(f"unsupported bridge_type: {bridge_type}")

        self.proj = builders[bridge_type]()
        self.ln = nn.LayerNorm(output_dim) if norm else nn.Identity()

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln(self.proj(x))
        return functional.normalize(x, p=2, dim=-1) if self.do_normalize else x


class Fusor(nn.Module):
    def __init__(self, chans, n_src, temp=1.0, topk=5, using_meta_features=True, learnable_weight=False,
            mode="mean_first", norm_meta=False, dropout=0.5):
        super().__init__()

        self.chans = chans
        self.temp = temp
        self.topk = topk
        self.learnable_weight = learnable_weight
        self.norm_meta = norm_meta
        self.mode = mode

        if using_meta_features:
            self._setup_dynamic_mode(n_src, dropout)
            if mode not in self.strategies:
                raise ValueError(f"unsupported fusor_mode: {mode}")
            self.executor = self.strategies[mode]
        else:
            initial_weight = torch.full((n_src,), 1.0 / n_src)
            if learnable_weight:
                self.weight = nn.Parameter(initial_weight)
            else:
                self.register_buffer("weight", initial_weight)
            self.executor = self._static_forward

        self.apply(self._init_weights)

    def _setup_dynamic_mode(self, n_src, dropout, input_dim=10):
        if self.mode == "linear":
            self.fc = nn.Sequential(
                nn.Linear(self.chans * input_dim, input_dim),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.Linear(input_dim, n_src),
            )
        else:
            self.fc = nn.Linear(input_dim, n_src)

        self.strategies = {"mean_first": self._mean_first, "mean_last": self._mean_last, "linear": self._linear}

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))

    def forward(self, batch_size, meta):
        if meta is None:
            out = self.executor(None)
            return out.expand(batch_size, -1) if out.dim() == 1 else out

        if meta.dim() == 4:  # ISRUC keeps a sequence dimension in meta features.
            meta = rearrange(meta, "b s c d -> (b s) c d")

        out = self.executor(meta)
        return out.expand(batch_size, -1) if out.dim() == 1 else out

    def _static_forward(self, _):
        return functional.softmax(self.weight / self.temp, dim=-1) if self.learnable_weight else self.weight

    def _mean_first(self, meta):
        pooled = meta.mean(dim=1)
        if self.norm_meta:
            pooled = functional.layer_norm(pooled, pooled.shape[1:])

        return functional.softmax(self.fc(pooled) / self.temp, dim=-1)

    def _mean_last(self, meta):
        return functional.softmax(self.fc(meta) / self.temp, dim=-1).mean(dim=1)

    def _linear(self, meta):
        return functional.softmax(self.fc(rearrange(meta, "b c d -> b (c d)")) / self.temp, dim=-1)
