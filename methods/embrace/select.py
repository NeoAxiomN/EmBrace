# methods/embrace/select.py

from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import sys

import hydra
from omegaconf import OmegaConf

from runtime.compilation import configure_native_jit
from runtime.configuration import CLI_CONFIG_NAME


@hydra.main(
    config_path=str(Path(__file__).resolve().parents[2] / "config"),
    config_name=CLI_CONFIG_NAME, version_base="1.1",
)
def main(config):
    settings = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    configure_native_jit()

    runtime_options = settings["runtime"]
    thread_count = int(os.environ.get("OMP_NUM_THREADS", runtime_options["torch_num_threads"]))
    os.environ.setdefault("OMP_NUM_THREADS", str(thread_count))
    os.environ.setdefault("MKL_NUM_THREADS", str(thread_count))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    import torch

    from data.datasets import create_datasets
    from runtime import DistributedRuntime, setup_seed
    from .data import close_datasets, create_dataloaders
    from .selector import Selector

    data = settings["data"]
    options = settings["selection"]
    torch.set_num_threads(thread_count)
    torch.set_num_interop_threads(runtime_options["torch_num_interop_threads"])
    setup_seed(options["seed"])
    runtime = DistributedRuntime.from_environment(False, runtime_options["device"])

    try:
        with redirect_stdout(sys.stderr):
            datasets = create_datasets(data["name"], data["path"], data.get("scale"))
            try:
                batch_size = data["batch_size"]
                loaders = create_dataloaders(
                    {split: datasets[split] for split in ("train", "val")},
                    batch_size, pin_memory=runtime.device.type == "cuda",
                )
                selector = Selector(
                    num_classes=data["num_classes"], model_sources=options["models"],
                    train_dataloader=loaders["train"], val_dataloader=loaders["val"], batch_size=batch_size,
                    device=runtime.device, dataset=data["name"], foundation_dirs=settings["model"]["foundation_dirs"],
                    dropout=settings["model"]["dropout"], sample_ratio=options["sample_ratio"],
                    n_dims=options["n_dims"], max_samples=options["max_samples"],
                )

                result = selector.select_best_model()
            finally:
                close_datasets(datasets)
    finally:
        runtime.close()

    result["parc_scores"] = {
        name: score if math.isfinite(score) else None
        for name, score in result["parc_scores"].items()
    }
    print(json.dumps({"dataset": data["name"], **result}, indent=2))


if __name__ == "__main__":
    main()
