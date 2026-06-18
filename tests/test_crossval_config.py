from collections.abc import Iterator

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from isic2018.cross_validate import CONFIG_DIR, _resolved_config_container  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def hydra_cleanup() -> Iterator[None]:
    yield
    GlobalHydra.instance().clear()


def test_crossval_config_dir_exists() -> None:
    assert (CONFIG_DIR / "crossval.yaml").is_file()


def test_crossval_config_composes(hydra_cleanup: None) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        # device=cpu pins the device profile so the composed config is host-independent.
        cfg = compose(config_name="crossval", overrides=["device=cpu", "num_folds=3"])

    # num_folds is a single source of truth: the datamodule follows the top-level value.
    assert cfg.num_folds == 3
    assert cfg.data.num_folds == 3
    # decode_size interpolates from the top-level image_size (the draft-decode floor tracks the
    # training resolution by default).
    assert cfg.data.decode_size == cfg.image_size
    assert cfg.data._target_.endswith("ISICCrossValDataModule")
    # Cross-validation reports to W&B online by default.
    assert cfg.logger.mode == "online"
    # Per-epoch validation image logging defaults to 6 images.
    assert cfg.num_val_images == 6


def test_resolved_config_container_resolves_when_possible() -> None:
    """With all interpolations resolvable, the helper returns concrete (resolved) values."""
    cfg = OmegaConf.create({"image_size": 384, "data": {"decode_size": "${image_size}"}})
    container = _resolved_config_container(cfg)
    assert container["data"]["decode_size"] == 384


def test_resolved_config_container_falls_back_on_unresolvable_interpolation() -> None:
    """A config with an interpolation that cannot resolve (no active Hydra job for the `hydra:`
    resolver) must not raise; the helper returns the unresolved interpolation string instead."""
    cfg = OmegaConf.create({"save_dir": "${hydra:runtime.output_dir}", "image_size": 384})
    container = _resolved_config_container(cfg)
    # Did not raise, and the unresolvable key kept its raw interpolation string while the
    # resolvable sibling is still present.
    assert container["save_dir"] == "${hydra:runtime.output_dir}"
    assert container["image_size"] == 384
