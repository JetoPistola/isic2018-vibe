"""Tests for device-profile selection: detection, config composition, and matmul precision.

These cover the project wiring (the resolver, the `configs/device/` group, and the runtime helper),
not framework behavior. They run on any host because the device profile is forced or the detector
is monkeypatched, so no GPU is required.
"""

from collections.abc import Iterator

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from isic2018 import device
from isic2018.train import CONFIG_DIR


@pytest.fixture
def hydra_cleanup() -> Iterator[None]:
    yield
    GlobalHydra.instance().clear()


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, True, "gpu"),  # CUDA wins over MPS
        (True, False, "gpu"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_detect_device_priority(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str
) -> None:
    """detect_device follows Lightning's accelerator=auto priority: CUDA > MPS > CPU."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert device.detect_device() == expected


# Expected per-profile knobs. CPU/MPS inherit the conservative base defaults; GPU carries the deltas.
_CPU_MPS = {
    "trainer.precision": 32,
    "data.num_workers": 4,
    "data.pin_memory": False,
    "optimizer.lr": 1e-3,
    "float32_matmul_precision": None,
}
_GPU = {
    "trainer.precision": "bf16-mixed",
    "data.num_workers": 16,
    "data.pin_memory": True,
    "data.batch_size": 32,
    "optimizer.lr": 1.5e-3,
    "float32_matmul_precision": "high",
}

# CPU/MPS keep each entrypoint's baseline batch size (real CV vs. synthetic single-run); the gpu
# profile overrides both to 32. Asserted separately because the baseline differs per entrypoint.
_BASELINE_BATCH = {"config": 8, "crossval": 16}


@pytest.mark.parametrize("config_name", ["config", "crossval"])
@pytest.mark.parametrize(
    ("profile", "expected"),
    [("cpu", _CPU_MPS), ("mps", _CPU_MPS), ("gpu", _GPU)],
)
def test_device_profile_composition(
    hydra_cleanup: None, config_name: str, profile: str, expected: dict[str, object]
) -> None:
    """Forcing device=<profile> selects the matching group and overrides trainer/data/optimizer."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name=config_name, overrides=[f"device={profile}"])

    for key, value in expected.items():
        assert OmegaConf.select(cfg, key) == value, key
    # CPU/MPS keep the entrypoint's baseline batch size; GPU overrides it (checked via _GPU above).
    if profile in ("cpu", "mps"):
        assert cfg.data.batch_size == _BASELINE_BATCH[config_name]
    # The default scheduler is now cosine for both entrypoints.
    assert cfg.scheduler._target_.endswith("CosineAnnealingLR")


@pytest.mark.parametrize("config_name", ["config", "crossval"])
def test_auto_path_selects_detected_profile(
    monkeypatch: pytest.MonkeyPatch, hydra_cleanup: None, config_name: str
) -> None:
    """Without a device= override, `${detect_device:}` drives selection from detect_device().

    Proves the defaults-list wiring (`- device: ${detect_device:}`) actually selects the group.
    OmegaConf resolvers are global, so the real resolver is restored afterward.
    """
    try:
        OmegaConf.register_new_resolver("detect_device", lambda: "gpu", replace=True)
        with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
            cfg = compose(config_name=config_name)
        assert cfg.trainer.precision == "bf16-mixed"
        assert cfg.data.pin_memory is True
        assert cfg.float32_matmul_precision == "high"
    finally:
        device.register_device_resolver()


@pytest.mark.parametrize("config_name", ["config", "crossval"])
def test_cli_override_beats_profile(hydra_cleanup: None, config_name: str) -> None:
    """A CLI override wins over the device profile (users retune batch/LR/precision this way)."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name=config_name,
            overrides=["device=gpu", "data.batch_size=2", "trainer.precision=32"],
        )
    assert cfg.data.batch_size == 2
    assert cfg.trainer.precision == 32


def test_apply_matmul_precision_sets_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    calls: list[str] = []

    def record(precision: str) -> None:
        calls.append(precision)

    monkeypatch.setattr(torch, "set_float32_matmul_precision", record)
    device.apply_matmul_precision(OmegaConf.create({"float32_matmul_precision": "high"}))
    assert calls == ["high"]


def test_apply_matmul_precision_noop_when_null(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    calls: list[str] = []

    def record(precision: str) -> None:
        calls.append(precision)

    monkeypatch.setattr(torch, "set_float32_matmul_precision", record)
    device.apply_matmul_precision(OmegaConf.create({"float32_matmul_precision": None}))
    assert calls == []
