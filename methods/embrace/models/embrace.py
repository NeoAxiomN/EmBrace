# methods/embrace/models/embrace.py

from pathlib import Path

from hydra.utils import instantiate
import torch
import torch.nn as nn

from .components import Bridge, Fusor
from .knowledge import KnowledgeExtractor, SUPPORTED_MODELS


def create_efm_model(name, dataset, num_classes, dropout, foundation_dir=None, use_pretrained_weights=True,
        device=None, *, with_head=True, model_spec=None):
    from models.foundation import MODEL_BUILDERS

    options = dict(model_spec or {})
    name = str(options.pop("name", name)).lower()
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"EmBrace has no alignment protocol for {name!r}")

    options.setdefault("foundation_dir", foundation_dir or "")
    options.update(dataset=dataset, num_classes=num_classes, dropout=dropout,
        use_pretrained_weights=use_pretrained_weights, with_head=with_head)

    if use_pretrained_weights:
        checkpoint = Path(options["foundation_dir"]).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"foundation checkpoint does not exist: {checkpoint}")
        options["foundation_dir"] = str(checkpoint)

    model = instantiate(options) if "_target_" in options else MODEL_BUILDERS[name](**options)
    if not isinstance(model, nn.Module) or not callable(getattr(model, "forward_features", None)):
        raise TypeError("EmBrace models must implement forward_features and expose a backbone")
    if not isinstance(getattr(model, "backbone", None), nn.Module):
        raise TypeError("EmBrace models must expose an nn.Module backbone")

    return model.to(device) if device is not None else model


class EmBrace(nn.Module):
    def __init__(self, target_name, source_names, dataset, chans, patch_num, num_classes, dropout=0.1,
            foundation_dirs=None, use_pretrained_weights=True, model_specs=None, fused_attn_layers=1,
            cbramod_mode="spatial", csbrain_mode="spatial", attn_softmax=False, input_dim=200, proj_dim=256,
            bridge_type="mlp", use_shared_bridge=True, use_unified_bridge=False, coupled_weight=True,
            fusor_temp=8.0, fusor_mode="mean_first", using_meta_features=True):
        super().__init__()

        self.target_name = target_name.lower()
        source_names = [name.lower() for name in source_names]
        if not source_names or len(set(source_names)) != len(source_names):
            raise ValueError("EmBrace requires non-empty, unique source names")
        unsupported = {self.target_name, *source_names}.difference(SUPPORTED_MODELS)
        if unsupported:
            raise ValueError(f"EmBrace does not yet define an alignment protocol for: {sorted(unsupported)}")

        foundation_dirs = foundation_dirs or {}
        specs = model_specs or {
            "target": {"name": self.target_name, "foundation_dir": foundation_dirs.get(self.target_name, "")},
            "sources": [
                {"name": name, "foundation_dir": foundation_dirs.get(name, "")} for name in source_names
            ],
        }
        build_options = dict(dataset=dataset, num_classes=num_classes, dropout=dropout,
            use_pretrained_weights=use_pretrained_weights)

        self.model_target = create_efm_model(self.target_name, model_spec=specs["target"], **build_options)
        self.model_sources = nn.ModuleDict({
            name: create_efm_model(name, model_spec=spec, **build_options, with_head=False)
            for name, spec in zip(source_names, specs["sources"], strict=True)
        })

        self.coupled_weight = coupled_weight
        self.using_meta_features = using_meta_features
        self.protocol_cfg = {
            "chans": chans, "patch_num": patch_num, "fused_layers": fused_attn_layers,
            "cbramod_mode": cbramod_mode, "csbrain_mode": csbrain_mode,
            "dataset": dataset, "softmax": attn_softmax,
        }

        self.ke = KnowledgeExtractor()
        bridge_kwargs = {"input_dim": input_dim, "output_dim": proj_dim, "bridge_type": bridge_type}
        shared_bridge = Bridge(**bridge_kwargs) if use_shared_bridge else None
        self.source_bridges = nn.ModuleDict()

        for name, model in self.model_sources.items():
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad = False

            self.source_bridges[name] = shared_bridge or Bridge(**bridge_kwargs)
            self.ke.register_efm(model.backbone, model_prefix=name, detach=True, namespace=f"source_{name}")

        self.target_bridge = (
            shared_bridge if use_unified_bridge and shared_bridge is not None else Bridge(**bridge_kwargs)
        )
        self.ke.register_efm(self.model_target.backbone, model_prefix=self.target_name, detach=False,
            namespace=f"target_{self.target_name}")

        fusor_kwargs = {
            "chans": chans, "n_src": len(self.model_sources), "temp": fusor_temp,
            "mode": fusor_mode, "using_meta_features": using_meta_features,
        }
        if coupled_weight:
            self.fusor = Fusor(**fusor_kwargs)
        else:
            self.fusor_attn = Fusor(**fusor_kwargs)
            self.fusor_emb = Fusor(**fusor_kwargs)

    def train(self, mode=True):
        super().train(mode)

        for source in self.model_sources.values():
            source.eval()

        return self

    def forward(self, x, meta=None):
        if not self.training:
            return {"logits": self.model_target(x)}

        if self.using_meta_features and meta is None:
            raise RuntimeError("EmBrace requires EEG meta features for its dynamic fusor.")

        batch_size = x.shape[0]
        self.ke.flush()
        sources = []

        for name, model in self.model_sources.items():
            with torch.no_grad():
                model.forward_features(x)

            # Source features stay frozen; their Bridge learns from the embedding loss.
            embedding, attention = self.ke.extract(name, f"source_{name}", self.source_bridges[name],
                self.protocol_cfg, batch_size)
            sources.append({"emb": embedding, "attn": attention})

        logits = self.model_target(x)
        target_embedding, target_attention = self.ke.extract(self.target_name, f"target_{self.target_name}",
            self.target_bridge, self.protocol_cfg, batch_size)

        if self.coupled_weight:
            weight_emb = weight_attn = self.fusor(batch_size, meta)
        else:
            weight_emb = self.fusor_emb(batch_size, meta)
            weight_attn = self.fusor_attn(batch_size, meta)

        knowledge_embedding = sum(weight.view(batch_size, 1, 1) * source["emb"]
            for weight, source in zip(weight_emb.unbind(1), sources))
        knowledge_attention = sum(weight.view(batch_size, 1, 1, 1) * source["attn"]
            for weight, source in zip(weight_attn.unbind(1), sources))
        if knowledge_embedding.shape != target_embedding.shape or knowledge_attention.shape != target_attention.shape:
            raise RuntimeError("source and target protocols produced incompatible fusion tensors")

        return {
            "logits": logits, "t_emb": target_embedding, "t_attn": target_attention,
            "k_emb": knowledge_embedding, "k_attn": knowledge_attention, "w_emb": weight_emb, "w_attn": weight_attn,
        }

    def close(self):
        self.ke.close()


def create_fuse_model(target_name, source_names, dataset, chans, patch_num, num_classes, dropout,
        foundation_dirs=None, device=None, **options):
    model = EmBrace(target_name, source_names, dataset, chans, patch_num, num_classes, dropout,
        foundation_dirs=foundation_dirs, **options)
    return model.to(device) if device is not None else model
