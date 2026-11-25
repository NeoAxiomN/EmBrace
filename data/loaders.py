# data/loaders.py

from typing import Any

from torch import device
from torch.utils.data import DataLoader

from data.datasets import create_datasets


def build_data_loaders(config: dict[str, Any], seed: int, runtime_device: device) -> dict[str, DataLoader]:
    dataset_name = config.get("name", config.get("type"))
    if dataset_name is None:
        raise ValueError("Dataset configuration requires 'name' or 'type'.")

    datasets = create_datasets(dataset=str(dataset_name).lower(), data_dir=config["path"], scale=config.get("scale"))

    batch_size = int(config.get("batch_size", 32))
    eval_batch_size = int(config.get("eval_batch_size", batch_size))

    return {
        split: DataLoader(
            dataset,
            batch_size=batch_size if split == "train" else eval_batch_size,
            shuffle=split == "train",
            num_workers=int(config.get("num_workers", 0)),
            pin_memory=bool(config.get("pin_memory", False)) and runtime_device.type == "cuda",
            persistent_workers=bool(config.get("persistent_workers", False)) and int(config.get("num_workers", 0)) > 0,
            collate_fn=getattr(dataset, "collate_fn", None),
        )
        for split, dataset in datasets.items()
    }
