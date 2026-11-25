# methods/embrace/selector/model_selector.py

import gc

import numpy as np
import torch
from tqdm import tqdm

from ..models import create_efm_model
from ..models.knowledge import SUPPORTED_MODELS
from .PARC import PARCEvaluator
from .utils import load_stratified_sampling_dataset


class Selector:
    def __init__(self, num_classes, model_sources, train_dataloader, val_dataloader, batch_size, device,
            dataset, foundation_dirs, dropout, sample_ratio=0.2, n_dims=None, *, max_samples=None):
        if not 0 <= sample_ratio <= 1:
            raise ValueError("selection.sample_ratio must be in [0, 1]")
        if max_samples is not None and (type(max_samples) is not int or max_samples < num_classes):
            raise ValueError("selection.max_samples must be null or an integer at least as large as data.num_classes")

        names = [name.lower() for name in model_sources]
        if not names or len(set(names)) != len(names):
            raise ValueError("selection.models must contain unique model names")
        if unsupported := set(names).difference(SUPPORTED_MODELS):
            raise ValueError(f"unsupported selection.models: {sorted(unsupported)}")
        if missing := [name for name in names if not foundation_dirs.get(name)]:
            raise ValueError(f"missing model.foundation_dirs entries for: {missing}")

        self.num_classes = num_classes
        self.model_sources = names
        self.train_data_loader = train_dataloader
        self.val_data_loader = val_dataloader
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.dataset = dataset
        self.foundation_dirs = foundation_dirs
        self.dropout = dropout
        self.sample_ratio = sample_ratio
        self.n_dims = n_dims
        self.max_samples = max_samples

    def _load_dataloader(self):
        if self.sample_ratio in (0, 1):
            loader = self.val_data_loader if self.sample_ratio == 1 else self.train_data_loader
            if self.max_samples is None or len(loader.dataset) <= self.max_samples:
                return loader
            return load_stratified_sampling_dataset(self.num_classes, self.batch_size,
                loader, None, 1, max_samples=self.max_samples)

        return load_stratified_sampling_dataset(self.num_classes, self.batch_size,
            self.train_data_loader, self.val_data_loader, self.sample_ratio, max_samples=self.max_samples)

    def select_best_model(self):
        scores = {}
        dataloader = self._load_dataloader()
        if not len(dataloader):
            raise ValueError("PARC needs a non-empty sample of train or validation data")
        evaluator = PARCEvaluator(self.n_dims)

        for name in self.model_sources:
            model = create_efm_model(name, dataset=self.dataset, num_classes=self.num_classes,
                dropout=self.dropout, foundation_dir=self.foundation_dirs[name],
                use_pretrained_weights=True, with_head=False, device=self.device).eval()

            feature_list, label_list = [], []

            with torch.no_grad():
                for batch in tqdm(dataloader, desc=f"PARC {name}", leave=False):
                    x, y = batch[:2]
                    x = x.to(self.device)
                    features = model.forward_features(x)
                    feature_list.append(features.reshape(features.shape[0], -1).float().cpu().numpy())
                    label_list.append(y.reshape(-1).cpu().numpy())

            features = np.concatenate(feature_list, axis=0)
            labels = np.concatenate(label_list, axis=0)
            scores[name] = evaluator.compute_parc(features, labels, self.num_classes)

            model.cpu()
            del model, feature_list, label_list, features, labels
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        valid = {name: score for name, score in scores.items() if np.isfinite(score)}
        if not valid:
            return {"best_model": None, "reason": "No candidate produced a finite PARC score.", "parc_scores": scores}

        best = max(valid, key=valid.get)
        return {"best_model": best, "reason": f"highest PARC score ({valid[best]:.6f})", "parc_scores": scores}
