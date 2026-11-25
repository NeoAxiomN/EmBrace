# methods/embrace/data/loaders.py

import torch
from torch.utils.data import DataLoader

from runtime.distributed import DistributedEvalSampler


def create_dataloaders(datasets, batch_size, eval_batch_size=None, num_workers=0, pin_memory=True,
        persistent_workers=False, distributed=False, rank=0, world_size=1, drop_last=False):
    from torch.utils.data.distributed import DistributedSampler

    loaders = {}

    for split, dataset in datasets.items():
        train = split == "train"
        sampler = None

        if distributed:
            sampler = (
                DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=drop_last)
                if train else DistributedEvalSampler(dataset, rank, world_size)
            )

        loaders[split] = DataLoader(dataset, batch_size=batch_size if train else eval_batch_size or batch_size,
            shuffle=train and sampler is None, sampler=sampler, num_workers=num_workers,
            pin_memory=pin_memory and torch.cuda.is_available(),
            persistent_workers=persistent_workers and num_workers > 0, drop_last=drop_last if train else False,
            collate_fn=getattr(dataset, "collate_fn", None))

    return loaders
