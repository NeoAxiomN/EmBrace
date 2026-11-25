# runtime/experiment.py

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import secrets
import subprocess
from typing import Any

import yaml

from runtime.configuration import _dump_yaml, write_configuration
from runtime.distributed import DistributedRuntime
from runtime.version import device_info, project_version


def code_revision(root: Path) -> dict[str, Any]:
    source_paths = [
        "models", "methods", "data", "criterion", "adaptation",
        "training", "evaluation", "runtime", "preprocessing",
        "config", "pyproject.toml",
    ]
    fingerprint = hashlib.sha256()

    for name in source_paths:
        source = root / name
        paths = [source] if source.is_file() else sorted(source.rglob("*"))

        for path in paths:
            if path.is_file() and path.suffix in {".py", ".yaml", ".toml"}:
                fingerprint.update(str(path.relative_to(root)).encode())
                fingerprint.update(path.read_bytes())

    identity = {"code_hash": fingerprint.hexdigest()}

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
        tracked = subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", *source_paths],
            cwd=root, capture_output=True
        )
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "--", *source_paths],
            cwd=root, check=True, capture_output=True, text=True,
        ).stdout.strip()

        return {**identity, "commit": commit, "code_dirty": bool(tracked.returncode or untracked)}
    except (OSError, subprocess.CalledProcessError):
        return {**identity, "commit": None, "code_dirty": None}


def create_experiment(
        *, runtime: DistributedRuntime, plan: dict[str, Any],
        config: dict[str, Any], seeds: list[int], method: str,
        artifact_root: str | Path | None = None, root: Path | None = None,
        version: str | None = None, metadata: dict[str, Any] | None = None) -> tuple[Path, str]:
    root = Path(root).expanduser().resolve() if root is not None else Path(__file__).resolve().parents[1]
    destination = Path(
        artifact_root if artifact_root is not None else plan.get("artifact_dir", "runs")
    ).expanduser()
    if not destination.is_absolute():
        destination = root / destination

    # Every rank participates before the primary process writes the manifest.
    hardware = {
        "world_size": runtime.world_size,
        "processes": runtime.gather_object(device_info(runtime.device, rank=runtime.rank)),
    }

    payload = None
    error = None
    if runtime.is_primary:
        try:
            started = datetime.now(timezone.utc)
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(plan["name"]).strip()).strip("-")
            stamp = started.strftime("%Y%m%d-%H%M%S")
            run_id = f"{slug or 'experiment'}-{stamp}-{secrets.token_hex(2)}"

            run_dir = destination / started.strftime("%Y%m%d") / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            (run_dir / "logs").mkdir()

            snapshot = _dump_yaml(config)
            (run_dir / "config.yaml").write_text(snapshot, encoding="utf-8")

            plan_snapshot = deepcopy(plan)
            plan_snapshot["config"] = "config.yaml"
            plan_snapshot["seeds"] = list(seeds)
            plan_bytes = yaml.safe_dump(plan_snapshot, sort_keys=False).encode("utf-8")

            (run_dir / "plan.yaml").write_bytes(plan_bytes)

            manifest = {**write_configuration(run_dir), **(metadata or {})}
            manifest.update(
                {
                    "run_id": run_id,
                    "name": plan["name"],
                    "method": method,
                    "version": version if version is not None else project_version(root),
                    "hardware": hardware,
                    "seeds": seeds,
                    "config_snapshot": "config.yaml",
                    "plan_snapshot": "plan.yaml",
                    "config_hash": hashlib.sha256(snapshot.encode()).hexdigest(),
                    **code_revision(root),
                }
            )
            (run_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
            payload = (str(run_dir), run_id)
        except Exception as exc:
            error = f"failed to create experiment: {type(exc).__name__}: {exc}"

    payload, error = runtime.broadcast((payload, error))
    if error is not None:
        raise RuntimeError(error)

    directory, identifier = payload

    return Path(directory), identifier
