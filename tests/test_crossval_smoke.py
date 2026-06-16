from collections.abc import Iterator
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from isic2018.cross_validate import CONFIG_DIR, run_cv

_BASE_OVERRIDES = [
    "model.encoder_weights=null",
    "image_size=64",
    "num_folds=2",
    "data.batch_size=2",
    "data.num_workers=0",
    "trainer.max_epochs=1",
    "+trainer.limit_train_batches=1",
    "+trainer.limit_val_batches=1",
]


@pytest.fixture
def hydra_cleanup() -> Iterator[None]:
    yield
    GlobalHydra.instance().clear()


def test_run_cv_smoke(tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None) -> None:
    image_dir, mask_dir = isic_fixture
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="crossval",
            overrides=[
                "logger=none",
                *_BASE_OVERRIDES,
                f"data.image_dir={image_dir}",
                f"data.mask_dir={mask_dir}",
            ],
        )

    summary = run_cv(cfg, output_dir=tmp_path)

    # The configured fold count is honored end-to-end (through the datamodule), not just that
    # run_cv completes.
    assert summary["num_folds"] == 2
    assert len(summary["folds"]) == 2
    assert {fold["fold"] for fold in summary["folds"]} == {0, 1}

    # Overall means exist for the validation metrics.
    assert "val/isic_score" in summary["overall"]
    assert "mean" in summary["overall"]["val/isic_score"]
    assert (tmp_path / "cv_summary.yaml").is_file()

    # Fit-only: no official validation/test split is used, so no test/* metric appears anywhere.
    all_keys = set(summary["overall"].keys())
    for fold in summary["folds"]:
        all_keys |= set(fold["metrics"].keys())
    assert not any(key.startswith("test/") for key in all_keys)


def test_run_cv_with_offline_wandb(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the W&B-enabled branch (per-fold runs, summary mutation, finishing, cv-summary).

    Uses ``logger.mode=offline`` so a real ``WandbLogger`` is created without network or
    credentials. This covers the code paths the ``logger=none`` smoke test skips.
    """
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    image_dir, mask_dir = isic_fixture
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="crossval",
            overrides=[
                "logger.mode=offline",
                # Keep this test focused on runner/W&B wiring; the image callback is covered
                # by dedicated unit tests.
                "num_val_images=0",
                *_BASE_OVERRIDES,
                f"data.image_dir={image_dir}",
                f"data.mask_dir={mask_dir}",
            ],
        )

    summary = run_cv(cfg, output_dir=tmp_path)

    assert summary["num_folds"] == 2
    assert (tmp_path / "cv_summary.yaml").is_file()
    # A real WandbLogger ran: per-fold and cv-summary runs wrote local files under the run dir.
    assert (tmp_path / "wandb").is_dir()
