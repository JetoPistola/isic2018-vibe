import shutil
from collections.abc import Iterator
from pathlib import Path

import lightning.pytorch as pl
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

import isic2018.cross_validate as cv
from isic2018.cross_validate import CONFIG_DIR, run_cv

_BASE_OVERRIDES = [
    # Pin the device profile and execution device so these training smoke tests are
    # host-independent (otherwise a CUDA host activates the gpu profile and trains on GPU).
    "device=cpu",
    "trainer.accelerator=cpu",
    "trainer.devices=1",
    "model.encoder_weights=null",
    "image_size=64",
    "num_folds=2",
    "data.batch_size=2",
    "data.num_workers=0",
    "trainer.max_epochs=1",
    "+trainer.limit_train_batches=1",
    "+trainer.limit_val_batches=1",
    # Disable the ensemble auto-run by default so these tests never depend on local test data or the
    # ${hydra:runtime.cwd} interpolation (run_cv is driven in-process here). The key exists in
    # crossval.yaml, so no leading "+". Tests covering the ensemble live in test_ensemble_test.py.
    "run_ensemble_test=false",
]


@pytest.fixture
def hydra_cleanup() -> Iterator[None]:
    yield
    GlobalHydra.instance().clear()


def _compose_cv(image_dir: Path, mask_dir: Path, *extra_overrides: str) -> DictConfig:
    """Compose the crossval config with the smoke overrides plus the fixture data dirs."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="crossval",
            overrides=[
                "logger=none",
                *_BASE_OVERRIDES,
                *extra_overrides,
                f"data.image_dir={image_dir}",
                f"data.mask_dir={mask_dir}",
            ],
        )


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


def test_restart_skips_completed_and_recomputes_cleared_fold(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None
) -> None:
    image_dir, mask_dir = isic_fixture
    run_cv(_compose_cv(image_dir, mask_dir), output_dir=tmp_path)

    fold0_result = tmp_path / "fold_0" / "fold_result.yaml"
    assert fold0_result.is_file()
    fold0_mtime = fold0_result.stat().st_mtime_ns

    # Clear fold 1 entirely (result + checkpoints) so the restart recomputes it from scratch.
    shutil.rmtree(tmp_path / "fold_1")

    summary = run_cv(_compose_cv(image_dir, mask_dir), output_dir=tmp_path)

    # Completed fold 0 was loaded from disk, not retrained: its result file is untouched.
    assert fold0_result.stat().st_mtime_ns == fold0_mtime
    # Cleared fold 1 was recomputed: its result and checkpoints exist again.
    assert (tmp_path / "fold_1" / "fold_result.yaml").is_file()
    assert (tmp_path / "fold_1" / "checkpoints" / "last.ckpt").is_file()
    assert summary["num_folds"] == 2
    assert {fold["fold"] for fold in summary["folds"]} == {0, 1}


def test_restart_pins_original_configuration(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None
) -> None:
    image_dir, mask_dir = isic_fixture
    run_cv(_compose_cv(image_dir, mask_dir, "num_folds=2"), output_dir=tmp_path)
    # The snapshot is the restart boundary: it must exist after the first run.
    assert (tmp_path / "crossval_config.yaml").is_file()

    # Restart-time override (num_folds=3) is ignored; the pinned 2-fold config wins.
    summary = run_cv(_compose_cv(image_dir, mask_dir, "num_folds=3"), output_dir=tmp_path)
    assert summary["num_folds"] == 2


def test_in_progress_fold_resumes_via_ckpt_path(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_dir, mask_dir = isic_fixture
    run_cv(_compose_cv(image_dir, mask_dir), output_dir=tmp_path)

    # Fold 0 -> in progress (result removed, last.ckpt kept); fold 1 -> not started (removed).
    (tmp_path / "fold_0" / "fold_result.yaml").unlink()
    last_ckpt = tmp_path / "fold_0" / "checkpoints" / "last.ckpt"
    assert last_ckpt.is_file()
    shutil.rmtree(tmp_path / "fold_1")

    captured: list[str | None] = []
    orig_fit = pl.Trainer.fit

    def spy_fit(self: pl.Trainer, *args: object, **kwargs: object) -> object:
        captured.append(kwargs.get("ckpt_path"))  # type: ignore[arg-type]
        return orig_fit(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pl.Trainer, "fit", spy_fit)

    run_cv(_compose_cv(image_dir, mask_dir), output_dir=tmp_path)

    # In-progress fold resumes from its last.ckpt; the freshly-cleared fold starts from None.
    assert captured == [str(last_ckpt), None]


def test_restart_continues_wandb_run_without_duplicating(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """W&B continuity: a non-completed fold reuses its saved run id; a completed fold is skipped."""
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    image_dir, mask_dir = isic_fixture

    def offline_cfg() -> DictConfig:
        with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
            return compose(
                config_name="crossval",
                overrides=[
                    "logger.mode=offline",
                    "num_val_images=0",
                    *_BASE_OVERRIDES,
                    f"data.image_dir={image_dir}",
                    f"data.mask_dir={mask_dir}",
                ],
            )

    run_cv(offline_cfg(), output_dir=tmp_path)

    # A fresh W&B-enabled fold persisted its run id before training.
    fold0_id_path = tmp_path / "fold_0" / "wandb_run_id.txt"
    assert fold0_id_path.is_file()
    fold0_id = fold0_id_path.read_text().strip()
    assert fold0_id

    # Earliest-interruption shape for fold 0: run id saved, but no result and no checkpoint.
    (tmp_path / "fold_0" / "fold_result.yaml").unlink()
    shutil.rmtree(tmp_path / "fold_0" / "checkpoints")
    # Fold 1 stays completed (its fold_result.yaml is intact).
    assert (tmp_path / "fold_1" / "fold_result.yaml").is_file()

    logger_calls: list[dict[str, object]] = []
    orig_build = cv._build_fold_logger  # pyright: ignore[reportPrivateUsage]

    def spy_build(*args: object, run_id: str | None = None, resume: str | None = None, **kwargs: object) -> object:
        logger_calls.append({"name": args[3], "run_id": run_id, "resume": resume})
        return orig_build(*args, run_id=run_id, resume=resume, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cv, "_build_fold_logger", spy_build)

    run_cv(offline_cfg(), output_dir=tmp_path)

    fold0_calls = [c for c in logger_calls if c["name"] == "fold0"]
    assert fold0_calls == [{"name": "fold0", "run_id": fold0_id, "resume": "allow"}]
    # The completed fold never rebuilds a logger.
    assert not any(c["name"] == "fold1" for c in logger_calls)
