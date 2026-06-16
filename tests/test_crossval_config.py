from collections.abc import Iterator

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from isic2018.cross_validate import CONFIG_DIR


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
    assert cfg.data._target_.endswith("ISICCrossValDataModule")
    # Cross-validation reports to W&B online by default.
    assert cfg.logger.mode == "online"
    # Per-epoch validation image logging defaults to 6 images.
    assert cfg.num_val_images == 6
