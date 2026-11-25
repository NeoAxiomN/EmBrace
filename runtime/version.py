# runtime/version.py

from pathlib import Path
import subprocess


def project_version(project_root: str | Path) -> str:
    command = ["git", "-C", str(Path(project_root)), "describe", "--tags", "--always", "--dirty"]

    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return "0.1.0"

    return result.stdout.strip() or "unknown"


def device_info(device, *, rank: int = 0) -> dict:
    import torch

    device = torch.device(device)
    info = {
        "rank": rank,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "gpu": None,
    }

    if device.type != "cuda":
        return info

    try:
        index = device.index if device.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        info["device"] = f"cuda:{index}"
        info["gpu"] = {
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "compute_capability": f"{properties.major}.{properties.minor}",
        }
    except Exception as exc:
        info["gpu_error"] = f"{type(exc).__name__}: {exc}"

    return info
