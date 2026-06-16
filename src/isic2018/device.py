"""Device-profile selection helpers.

Training-relevant settings (precision, dataloader knobs, batch size, LR) differ between a CPU/MPS
development machine and a CUDA training GPU. Rather than re-tune them by hand, a small Hydra config
group (``configs/device/{cpu,mps,gpu}.yaml``) holds one profile per device, and the profile is
selected automatically from detected hardware via the ``detect_device`` OmegaConf resolver used in
the entrypoint configs' defaults list (``- device: ${detect_device:}``).

The resolver must be registered before Hydra composes the config, so each entrypoint calls
:func:`register_device_resolver` at import time.
"""

from __future__ import annotations

from typing import Any

from omegaconf import OmegaConf


def detect_device() -> str:
    """Return the device profile name (``"gpu"``, ``"mps"``, or ``"cpu"``).

    Mirrors Lightning's ``accelerator: auto`` priority (CUDA > MPS > CPU), so by default the
    selected profile matches the device training actually runs on. ``torch`` is imported lazily so
    merely importing this module (e.g. to register the resolver) stays cheap.
    """
    import torch

    if torch.cuda.is_available():
        return "gpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def register_device_resolver() -> None:
    """Register the ``detect_device`` OmegaConf resolver.

    Idempotent (``replace=True``) so repeated imports/test runs do not raise.
    """
    OmegaConf.register_new_resolver("detect_device", detect_device, replace=True)


def apply_matmul_precision(cfg: Any) -> None:
    """Apply the profile's ``float32_matmul_precision`` (e.g. TF32 on CUDA), if set.

    A global torch setting; only meaningful on CUDA and gated to the GPU profile, which is the only
    one that sets a non-null value. A no-op on CPU/MPS.
    """
    precision = cfg.get("float32_matmul_precision")
    if precision:
        import torch

        torch.set_float32_matmul_precision(precision)
