from collections.abc import Iterator
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from isic2018.data.datamodule import ISICDataModule
from isic2018.losses.combined import BCEDiceLoss
from isic2018.models.lit_module import LitSegmentation
from isic2018.train import CONFIG_DIR

# Small overrides keep instantiation fast and offline. device=cpu pins the device profile so the
# composed config is deterministic regardless of the host's hardware.
_FAST_OVERRIDES = [
    "device=cpu",
    "image_size=32",
    "model.encoder_weights=null",
    "data.train_length=4",
    "data.val_length=2",
    "data.test_length=2",
    "data.batch_size=2",
    "data.num_workers=0",
]


@pytest.fixture
def hydra_cleanup() -> Iterator[None]:
    yield
    GlobalHydra.instance().clear()


def _compose(overrides: list[str]) -> DictConfig:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


def test_config_dir_exists() -> None:
    assert CONFIG_DIR.is_dir()
    assert (CONFIG_DIR / "config.yaml").is_file()


def test_default_config_instantiates(hydra_cleanup: None) -> None:
    cfg = _compose(_FAST_OVERRIDES)
    datamodule = instantiate(cfg.data)
    assert isinstance(datamodule, ISICDataModule)
    loss = instantiate(cfg.loss)
    assert isinstance(loss, BCEDiceLoss)

    model = instantiate(cfg.model)
    optimizer = instantiate(cfg.optimizer)
    scheduler = instantiate(cfg.scheduler) if cfg.get("scheduler") is not None else None
    # Instantiate the LightningModule through its Hydra `module` group (matching run()).
    module = instantiate(cfg.module, model=model, loss=loss, optimizer=optimizer, scheduler=scheduler)
    assert isinstance(module, LitSegmentation)


def test_swappable_overrides_compose(hydra_cleanup: None) -> None:
    cfg = _compose([*_FAST_OVERRIDES, "logger=none", "scheduler=cosine", "image_size=64"])
    assert cfg.logger is None
    assert cfg.image_size == 64

    scheduler_partial: Any = instantiate(cfg.scheduler)
    # T_max interpolates from trainer.max_epochs.
    assert scheduler_partial.keywords["T_max"] == cfg.trainer.max_epochs


def test_fast_dev_run_resolves_cosine_t_max(hydra_cleanup: None) -> None:
    """fast_dev_run must define max_epochs so the default cosine scheduler's
    T_max=${trainer.max_epochs} resolves (otherwise `trainer=fast_dev_run` crashes)."""
    cfg = _compose([*_FAST_OVERRIDES, "trainer=fast_dev_run"])
    assert cfg.trainer.max_epochs == 1
    scheduler_partial: Any = instantiate(cfg.scheduler)
    assert scheduler_partial.keywords["T_max"] == 1
