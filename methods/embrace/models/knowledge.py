# methods/embrace/models/knowledge.py

import re

import torch
from torch import nn
from torch.nn import functional
from einops import rearrange

from models.foundation.csbrain.utils import get_csbrain_config, load_dataset_configs


SUPPORTED_MODELS = frozenset({"cbramod", "codebrain", "csbrain", "labram"})


def _natural_sort_key(value):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"([0-9]+)", value)]


class KnowledgeExtractor:
    def __init__(self):
        self.knowledge_attn = {}
        self.knowledge_emb = {}
        self.handles = []

    def register_efm(self, model, model_prefix, detach=False, namespace=None):
        prefix = namespace or model_prefix

        for name, module in model.named_modules():
            if isinstance(module, nn.MultiheadAttention):
                kind = "window_" if "inter_window_attn" in name else "region_" if "inter_region_attn" in name else ""
                key = f"{prefix}_attn_{kind}{name}"
                self.handles.append(module.register_forward_pre_hook(self._request_attention_weights, with_kwargs=True))
                self.handles.append(module.register_forward_hook(
                    self._hook_factory(self.knowledge_attn, key, "output_index_1", detach)))
            elif name.endswith("attn.attn_drop"):
                key = f"{prefix}_attn_{name.replace('.attn.attn_drop', '')}"
                self.handles.append(module.register_forward_hook(
                    self._hook_factory(self.knowledge_attn, key, "input", detach)))

            # Legacy hook captured raw LaBraM `patch_embed` (TemporalConv) before `pos_embed` and `time_embed`.
            # if name.endswith("patch_embed") or (model_prefix != "labram" and name.endswith("patch_embedding")):
            #     self.handles.append(module.register_forward_hook(
            #         self._hook_factory(self.knowledge_emb, f"{prefix}_emb", "output", detach)))
            if model_prefix == "labram" and name.endswith("pos_drop"):
                self.handles.append(module.register_forward_hook(
                    self._hook_factory(self.knowledge_emb, f"{prefix}_emb", "input", detach)))
            elif model_prefix != "labram" and (name.endswith("patch_embed") or name.endswith("patch_embedding")):
                self.handles.append(module.register_forward_hook(
                    self._hook_factory(self.knowledge_emb, f"{prefix}_emb", "output", detach)))

    @staticmethod
    def _hook_factory(storage, key, mode, detach):
        def hook(_, inputs, output):
            value = inputs[0] if mode == "input" else output[1] if mode == "output_index_1" else output
            storage[key] = value.detach() if detach else value

        return hook

    @staticmethod
    def _request_attention_weights(_, args, kwargs):
        args = list(args)

        for index, name, value in ((4, "need_weights", True), (6, "average_attn_weights", False)):
            if len(args) > index:
                args[index] = value
                kwargs.pop(name, None)
            else:
                kwargs[name] = value

        return tuple(args), kwargs

    def extract(self, name, prefix, bridge, cfg, batch_size):
        embedding = self.knowledge_emb.get(f"{prefix}_emb")
        if embedding is None:
            raise RuntimeError(
                f"unable to extract embedding for {prefix}; available keys: {sorted(self.knowledge_emb)}")

        if name == "labram":
            embedding = embedding[:, 1:, :]
        embedding = embedding.contiguous().view(batch_size, -1, 200)
        if name == "csbrain":
            embedding = self._align_emb(embedding, cfg["dataset"], cfg["chans"], cfg["patch_num"])

        embedding = bridge(embedding)

        if name == "cbramod":
            attention = self._align_cbramod(
                prefix, cfg["fused_layers"], cfg["chans"], cfg["patch_num"],
                batch_size, cfg["cbramod_mode"], cfg["softmax"],
            )
        elif name == "csbrain":
            attention = self._align_csbrain(
                prefix, cfg["fused_layers"], cfg["chans"], cfg["patch_num"],
                batch_size, cfg["dataset"], cfg["csbrain_mode"], cfg["softmax"],
            )
        else:
            attention = self._base_attn(prefix, cfg["fused_layers"], cfg["softmax"])
            if name == "labram" and attention is not None:
                attention = attention[:, :, 1:, 1:]

        if attention is None:
            raise RuntimeError(
                f"unable to extract attention for {prefix}; available keys: {sorted(self.knowledge_attn)}")

        return embedding, attention

    def _base_attn(self, prefix, fused_layers, softmax=False):
        keys = sorted((key for key in self.knowledge_attn if key.startswith(f"{prefix}_attn")), key=_natural_sort_key)
        if not keys:
            return None

        attention = torch.mean(torch.stack([self.knowledge_attn[key] for key in keys], dim=1), dim=2)
        attention = attention[:, -fused_layers:]
        return functional.softmax(attention, dim=-1) if softmax else attention

    def _align_cbramod(self, prefix, fused_layers, chans, patch_num, batch_size, mode, softmax):
        spatial_keys = sorted((key for key in self.knowledge_attn
            if f"{prefix}_attn" in key and "self_attn_s" in key), key=_natural_sort_key)
        # temporal_keys = sorted((key for key in self.knowledge_attn
        #     if f"{prefix}_attn" in key and "self_attn_t" in key), key=_natural_sort_key)
        if not spatial_keys:
            return None

        device = self.knowledge_attn[spatial_keys[0]].device
        spatial = torch.mean(torch.stack([self.knowledge_attn[key] for key in spatial_keys], dim=1), dim=2)
        spatial = rearrange(spatial[:, -fused_layers:], "(b p) l c1 c2 -> b l p c1 c2", b=batch_size, p=patch_num)

        if mode == "dense":
            attention = spatial.mean(dim=2).repeat_interleave(patch_num, dim=2).repeat_interleave(patch_num, dim=3)
        else:
            attention = torch.zeros((batch_size, fused_layers, chans * patch_num, chans * patch_num), device=device)
            for patch_index in range(patch_num):
                indices = torch.arange(chans, device=device) * patch_num + patch_index
                attention[:, :, indices.unsqueeze(1), indices] += spatial[:, :, patch_index]

        # Dual mode is temporarily disabled; keep spatial alignment only.
        # if mode == "dual" and temporal_keys:
        #     temporal = torch.mean(torch.stack([self.knowledge_attn[key] for key in temporal_keys], dim=1), dim=2)
        #     temporal = rearrange(temporal[:, -fused_layers:], "(b c) l p1 p2 -> b l c p1 p2", b=batch_size, c=chans)
        #
        #     for channel_index in range(chans):
        #         indices = torch.arange(patch_num, device=device) + channel_index * patch_num
        #         attention[:, :, indices.unsqueeze(1), indices] += temporal[:, :, channel_index]

        return functional.softmax(attention, dim=-1) if softmax else attention

    @staticmethod
    def _csbrain_channel_indices(dataset):
        _, sorted_indices, keep_indices = get_csbrain_config(dataset, load_dataset_configs())
        return [keep_indices[index] for index in sorted_indices]

    def _align_csbrain(
            self, prefix, fused_layers, chans, patch_num,
            batch_size, dataset, mode, softmax):
        # window_keys = sorted((key for key in self.knowledge_attn if f"{prefix}_attn_window" in key),
        #     key=_natural_sort_key)
        region_keys = sorted(
            (key for key in self.knowledge_attn if f"{prefix}_attn_region" in key),
            key=_natural_sort_key,
        )
        if not region_keys:
            return None

        region_raw = torch.mean(torch.stack([self.knowledge_attn[key] for key in region_keys], dim=1), dim=2)
        region_raw = region_raw[:, -fused_layers:].contiguous()
        channel_indices = torch.tensor(self._csbrain_channel_indices(dataset), device=region_raw.device)

        region = rearrange(region_raw, "(b p) l c1 c2 -> b l p c1 c2", b=batch_size, p=patch_num)
        attention = torch.zeros(
            (batch_size, fused_layers, chans * patch_num, chans * patch_num),
            device=region_raw.device, dtype=region_raw.dtype,
        )

        for patch_index in range(patch_num):
            indices = patch_index + channel_indices * patch_num
            attention[:, :, indices.unsqueeze(1), indices] = region[:, :, patch_index]

        # Dual mode is temporarily disabled; keep spatial (inter-region) alignment only.
        # if mode == "dual" and window_keys:
        #     window_raw = torch.mean(torch.stack([self.knowledge_attn[key] for key in window_keys], dim=1), dim=2)
        #     window_raw = window_raw[:, -fused_layers:].contiguous()
        #     window_size = min(patch_num, 5)
        #     num_windows = patch_num // window_size
        #     window = rearrange(window_raw, "(b ws c) l w1 w2 -> b ws c l w1 w2",
        #         b=batch_size, ws=window_size, c=len(channel_indices))
        #
        #     for window_offset in range(window_size):
        #         for channel_index, original_channel in enumerate(channel_indices):
        #             indices = torch.arange(num_windows, device=region_raw.device) * window_size + window_offset
        #             indices = indices + original_channel * patch_num
        #             attention[:, :, indices.unsqueeze(1), indices] += window[:, window_offset, channel_index]

        return functional.softmax(attention, dim=-1) if softmax else attention

    @staticmethod
    def _align_emb(embedding, dataset, chans, patch_num):
        channel_indices = KnowledgeExtractor._csbrain_channel_indices(dataset)
        if channel_indices == list(range(chans)):
            return embedding.contiguous()

        aligned = torch.zeros(embedding.shape[0], chans * patch_num, embedding.shape[-1],
            device=embedding.device, dtype=embedding.dtype)
        full_indices = torch.tensor(
            [channel * patch_num + patch for channel in channel_indices for patch in range(patch_num)],
            device=embedding.device)

        aligned[:, full_indices] = embedding
        return aligned.contiguous()

    def flush(self):
        self.knowledge_attn.clear()
        self.knowledge_emb.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()

        self.handles.clear()
        self.flush()
