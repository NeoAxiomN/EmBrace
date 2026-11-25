# runtime/distributed.py

import os

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Sampler


class DistributedEvalSampler(Sampler[int]):
    def __init__(self, dataset, rank: int, world_size: int):
        self.dataset_size = len(dataset)
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        return iter(range(self.rank, self.dataset_size, self.world_size))

    def __len__(self):
        return max(0, (self.dataset_size - self.rank + self.world_size - 1) // self.world_size)


class DistributedRuntime:
    def __init__(
            self, enabled: bool, device: torch.device,
            rank: int = 0, world_size: int = 1, owns_group: bool = False,
            find_unused_parameters: bool = False, static_graph: bool = False):
        self.enabled = enabled
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.owns_group = owns_group
        self.find_unused_parameters = find_unused_parameters
        self.static_graph = static_graph

    @classmethod
    def from_environment(
            cls, requested: bool, device_name: str = "auto",
            find_unused_parameters: bool = False, static_graph: bool = False) -> "DistributedRuntime":
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if not requested and world_size == 1:
            return cls(
                False, cls._device(device_name),
                find_unused_parameters=find_unused_parameters, static_graph=static_graph,
            )

        if world_size == 1:
            return cls(
                False, cls._device(device_name),
                find_unused_parameters=find_unused_parameters, static_graph=static_graph,
            )

        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        device = cls._device(device_name, local_rank)

        backend = "nccl" if device.type == "cuda" else "gloo"
        owns_group = False

        if not dist.is_initialized():
            if device.type == "cuda":
                torch.cuda.set_device(device)
                dist.init_process_group(backend=backend, device_id=device)
            else:
                dist.init_process_group(backend=backend)

            owns_group = True

        return cls(
            True, device, rank=rank, world_size=world_size, owns_group=owns_group,
            find_unused_parameters=find_unused_parameters, static_graph=static_graph,
        )

    @staticmethod
    def _device(name: str, local_rank: int | None = None) -> torch.device:
        if name == "cpu" or not torch.cuda.is_available():
            return torch.device("cpu")

        index = local_rank if name in {"auto", "cuda"} else int(name)

        return torch.device("cuda", index)

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    def wrap_model(self, model: nn.Module) -> nn.Module:
        if not self.enabled:
            return model

        if self.device.type == "cuda":
            return DistributedDataParallel(model, device_ids=[self.device.index],
                find_unused_parameters=(self.find_unused_parameters and not self.static_graph),
                static_graph=self.static_graph)
        return DistributedDataParallel(
            model,
            find_unused_parameters=(self.find_unused_parameters and not self.static_graph),
            static_graph=self.static_graph
        )

    def prepare_loader(self, loader: DataLoader, seed: int) -> DataLoader:
        if not self.enabled:
            return loader

        sampler = DistributedSampler(
            loader.dataset, num_replicas=self.world_size, rank=self.rank, shuffle=True, seed=seed,
        )

        return DataLoader(
            loader.dataset, batch_size=loader.batch_size, sampler=sampler, num_workers=loader.num_workers,
            collate_fn=loader.collate_fn, pin_memory=loader.pin_memory, drop_last=loader.drop_last,
        )

    def prepare_eval_loader(self, loader: DataLoader) -> DataLoader:
        if not self.enabled:
            return loader

        return DataLoader(
            loader.dataset, batch_size=loader.batch_size,
            sampler=DistributedEvalSampler(loader.dataset, self.rank, self.world_size),
            num_workers=loader.num_workers, collate_fn=loader.collate_fn,
            pin_memory=loader.pin_memory, drop_last=False,
        )

    def gather_object(self, value):
        if not self.enabled:
            return [value]

        values = [None for _ in range(self.world_size)]
        dist.all_gather_object(values, value)
        return values

    def barrier(self):
        if self.enabled:
            if self.device.type == "cuda":
                dist.barrier(device_ids=[self.device.index])
                return
            dist.barrier()

    def broadcast(self, value):
        if not self.enabled:
            return value
        values = [value if self.is_primary else None]
        dist.broadcast_object_list(values, src=0)
        return values[0]

    def broadcast_model(self, model: nn.Module):
        if not self.enabled:
            return

        for parameter in model.parameters():
            dist.broadcast(parameter.data, src=0)
        for buffer in model.buffers():
            dist.broadcast(buffer.data, src=0)

    def close(self):
        if self.owns_group and dist.is_initialized():
            dist.destroy_process_group()
            self.owns_group = False
