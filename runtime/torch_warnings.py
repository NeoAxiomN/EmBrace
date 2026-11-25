# runtime/torch_warnings.py

# These filters keep distributed training logs readable while leaving model
# implementations unchanged.  The filters are deliberately matched to the
# full warning category and a stable message prefix so unrelated warnings still
# surface normally.

import os
import warnings

_KNOWN_WARNINGS = (
    (
        r"^`torch\.nn\.utils\.weight_norm` is deprecated in favor of "
        r"`torch\.nn\.utils\.parametrizations\.weight_norm`\.",
        FutureWarning,
    ),
    (
        r"^dropout2d: Received a 3D input to dropout2d and assuming that "
        r"channel-wise 1D dropout behavior is desired",
        UserWarning,
    ),
    (r"^Grad strides do not match bucket view strides\.", UserWarning),
)


def configure_torch_warnings() -> None:
    action = "once" if os.environ.get("RANK", "0") == "0" else "ignore"

    for message, category in _KNOWN_WARNINGS:
        warnings.filterwarnings(action, message=message, category=category)
