from collections.abc import Iterator
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from isic2018.models.lit_module import LitSegmentation
from isic2018.train import CONFIG_DIR, run


@pytest.fixture
def hydra_cleanup() -> Iterator[None]:
    yield
    GlobalHydra.instance().clear()


def test_fast_dev_run_completes(tmp_path: Path, hydra_cleanup: None) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="config",
            overrides=[
                "trainer=fast_dev_run",
                # Pin device profile and execution device so the test is host-independent
                # (the gpu profile would otherwise activate, and accelerator=auto train on CUDA).
                "device=cpu",
                "trainer.accelerator=cpu",
                "trainer.devices=1",
                "logger=none",
                "model.encoder_weights=null",
                "image_size=64",
                "data.batch_size=2",
                "data.num_workers=0",
                f"trainer.default_root_dir={tmp_path}",
            ],
        )

    datamodule = instantiate(cfg.data)
    model = instantiate(cfg.model)
    loss = instantiate(cfg.loss)
    optimizer = instantiate(cfg.optimizer)
    module = LitSegmentation(model=model, loss=loss, optimizer=optimizer, scheduler=None, threshold=cfg.threshold)

    trainer = instantiate(cfg.trainer, logger=False, callbacks=[])
    trainer.fit(module, datamodule=datamodule)
    trainer.test(module, datamodule=datamodule)

    assert trainer.state.finished
    assert "test/isic_score" in trainer.callback_metrics


def test_run_entrypoint_in_process(tmp_path: Path, hydra_cleanup: None) -> None:
    """Exercise the real run() path: default trainer + callbacks, config writing, fit+test."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="config",
            overrides=[
                # Pin device profile and execution device so the test is host-independent.
                "device=cpu",
                "trainer.accelerator=cpu",
                "trainer.devices=1",
                "logger=none",
                "model.encoder_weights=null",
                "image_size=64",
                "data.batch_size=2",
                "data.num_workers=0",
                "data.train_length=4",
                "data.val_length=2",
                "data.test_length=2",
                "trainer.max_epochs=1",
                "+trainer.limit_train_batches=1",
                "+trainer.limit_val_batches=1",
                "run_test=false",
                f"trainer.default_root_dir={tmp_path}",
            ],
        )

    metrics = run(cfg, output_dir=tmp_path)

    # Default ModelCheckpoint monitors val/isic_score: the metric name must actually be
    # logged, otherwise checkpointing silently never triggers on the monitored value.
    assert "val/isic_score" in metrics
    assert (tmp_path / "config_resolved.yaml").is_file()
    assert (tmp_path / "train.log").is_file()
    # Default callbacks include ModelCheckpoint -> a checkpoint is written under the run dir.
    assert list(tmp_path.rglob("*.ckpt"))
