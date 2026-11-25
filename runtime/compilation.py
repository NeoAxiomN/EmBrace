# runtime/compilation.py

import os
from pathlib import Path
import sys
import sysconfig
import warnings


def configure_native_jit() -> bool:
    if "TORCH_DISABLE_NATIVE_JIT" in os.environ or "torch" in sys.modules:
        return False

    scheme = sysconfig.get_default_scheme()
    if scheme == "posix_local":
        scheme = "posix_prefix"
    paths = sysconfig.get_paths(scheme=scheme)
    includes = [paths.get("include"), paths.get("platinclude")]
    for name in ("CPATH", "C_INCLUDE_PATH"):
        includes.extend(os.environ.get(name, "").split(os.pathsep))
    if any((Path(path) / "Python.h").is_file() for path in includes if path):
        return False

    os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"
    warnings.warn(
        "Python.h was not found; setting TORCH_DISABLE_NATIVE_JIT=1 to use "
        "built-in PyTorch operators. CUDA GPU training remains enabled.",
        RuntimeWarning,
        stacklevel=2,
    )
    return True
