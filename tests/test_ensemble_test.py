"""Tests for the logit-averaging ensemble test (original-resolution scoring + optional mask export)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
import yaml
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf, open_dict
from PIL import Image
from torchmetrics import MetricCollection

import isic2018.ensemble_test as et
from isic2018.cross_validate import CONFIG_DIR, run_cv
from isic2018.data.transforms import letterbox_geometry
from isic2018.metrics.segmentation import DiceMetric, IoUMetric, ISICScore

# Host-independent CPU smoke overrides, mirroring tests/test_crossval_smoke.py.
_BASE = [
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
]


@pytest.fixture
def hydra_cleanup() -> Iterator[None]:
    yield
    GlobalHydra.instance().clear()


def _compose(image_dir: Path, mask_dir: Path, *extra: str) -> DictConfig:
    """Compose the crossval config with smoke overrides; test + train dirs point at the fixture."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="crossval",
            overrides=[
                "logger=none",
                *_BASE,
                f"data.image_dir={image_dir}",
                f"data.mask_dir={mask_dir}",
                f"test_image_dir={image_dir}",
                f"test_mask_dir={mask_dir}",
                *extra,
            ],
        )


def _run_tiny_cv(image_dir: Path, mask_dir: Path, output_dir: Path) -> None:
    """Train a tiny 2-fold CV (ensemble auto-run disabled) to produce fold checkpoints."""
    run_cv(_compose(image_dir, mask_dir, "run_ensemble_test=false"), output_dir=output_dir)


def _stub_checkpoints(*_args: object, **_kwargs: object) -> list[Path]:
    """Stand in for find_fold_checkpoints so checkpoint discovery is bypassed in unit tests."""
    return [Path("x")]


class _ConstLogitModule:
    """Stub ensemble member whose forward returns a constant logit field (for averaging tests)."""

    def __init__(self, value: float) -> None:
        self.value = value
        self.threshold = 0.5
        self.test_metrics = MetricCollection(
            {"dice": DiceMetric(), "iou": IoUMetric(), "isic_score": ISICScore()}, prefix="test/"
        )

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        return torch.full((images.shape[0], 1, images.shape[2], images.shape[3]), self.value)

    def eval(self) -> _ConstLogitModule:
        return self

    def to(self, device: torch.device) -> _ConstLogitModule:
        return self


def test_find_fold_checkpoints_selects_best_and_rejects_ambiguous(tmp_path: Path) -> None:
    for fold in (0, 1):
        ckpt_dir = tmp_path / f"fold_{fold}" / "checkpoints"
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "last.ckpt").write_bytes(b"")
        (ckpt_dir / f"epoch00-isic0.5{fold}.ckpt").write_bytes(b"")

    found = et.find_fold_checkpoints(tmp_path, num_folds=2)
    assert [p.name for p in found] == ["epoch00-isic0.50.ckpt", "epoch00-isic0.51.ckpt"]

    # Zero candidates (only last.ckpt) -> dedicated error.
    extra = tmp_path / "fold_2" / "checkpoints"
    extra.mkdir(parents=True)
    (extra / "last.ckpt").write_bytes(b"")
    with pytest.raises(et.EnsembleCheckpointError):
        et.find_fold_checkpoints(tmp_path, num_folds=3)

    # Two candidates -> dedicated error.
    (extra / "a.ckpt").write_bytes(b"")
    (extra / "b.ckpt").write_bytes(b"")
    with pytest.raises(et.EnsembleCheckpointError):
        et.find_fold_checkpoints(tmp_path, num_folds=3)

    # Missing fold dir -> dedicated error.
    with pytest.raises(et.EnsembleCheckpointError):
        et.find_fold_checkpoints(tmp_path, num_folds=4)


def test_standalone_end_to_end(tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None) -> None:
    image_dir, mask_dir = isic_fixture
    _run_tiny_cv(image_dir, mask_dir, tmp_path)

    cfg = _compose(image_dir, mask_dir)
    metrics = et.run_ensemble_test(cfg, output_dir=tmp_path)

    assert set(metrics) == set(et.TEST_METRIC_KEYS)
    assert all(isinstance(v, float) for v in metrics.values())
    written = yaml.safe_load((tmp_path / et.ENSEMBLE_RESULT_NAME).read_text())
    assert set(written) == set(et.TEST_METRIC_KEYS)


def test_logit_averaging_not_metric_averaging(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ensemble averages logits, not per-model metrics.

    Model A predicts all-foreground (logit +10), model B all-background (logit -10). The averaged
    logit is 0 -> sigmoid 0.5 >= 0.5 -> all-foreground, so the ensemble Dice equals A's (0.4 on the
    fixture's rectangular GT) and is distinct from the per-model metric mean (0.2).
    """
    image_dir, mask_dir = isic_fixture
    cfg = _compose(image_dir, mask_dir)
    monkeypatch.setattr(et, "find_fold_checkpoints", _stub_checkpoints)

    def dice_for(values: list[float]) -> float:
        def _load(*_args: object, **_kwargs: object) -> list[_ConstLogitModule]:
            return [_ConstLogitModule(v) for v in values]

        monkeypatch.setattr(et, "load_ensemble_modules", _load)
        return et.evaluate_ensemble(cfg, tmp_path, torch.device("cpu"))["test/dice"]

    dice_a = dice_for([10.0])
    dice_b = dice_for([-10.0])
    dice_ab = dice_for([10.0, -10.0])

    assert dice_ab == pytest.approx(dice_a, abs=1e-4)
    assert dice_ab != pytest.approx((dice_a + dice_b) / 2, abs=1e-3)


def test_auto_run_integration(tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None) -> None:
    image_dir, mask_dir = isic_fixture
    summary = run_cv(_compose(image_dir, mask_dir), output_dir=tmp_path)

    assert "test_ensemble" in summary
    assert set(summary["test_ensemble"]) == set(et.TEST_METRIC_KEYS)
    written = yaml.safe_load((tmp_path / "cv_summary.yaml").read_text())
    assert "test_ensemble" in written

    # Per-fold / overall metrics stay validation-only; the ensemble lives only under test_ensemble.
    assert not any(key.startswith("test/") for key in summary["overall"])
    for fold in summary["folds"]:
        assert not any(key.startswith("test/") for key in fold["metrics"])


def test_auto_run_skips_when_test_data_missing(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None
) -> None:
    image_dir, mask_dir = isic_fixture
    missing = tmp_path / "does_not_exist"
    cfg = _compose(image_dir, mask_dir, f"test_image_dir={missing}", f"test_mask_dir={missing}")

    summary = run_cv(cfg, output_dir=tmp_path)

    assert "test_ensemble" not in summary
    assert not (tmp_path / et.ENSEMBLE_RESULT_NAME).exists()
    # The validation-only summary is still complete on disk.
    assert (tmp_path / "cv_summary.yaml").is_file()


def test_auto_run_legacy_config_without_new_keys(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None
) -> None:
    image_dir, mask_dir = isic_fixture
    cfg = _compose(image_dir, mask_dir)
    # Simulate a pinned crossval_config.yaml predating this feature.
    with open_dict(cfg):
        del cfg.test_image_dir
        del cfg.test_mask_dir
        del cfg.run_ensemble_test

    summary = run_cv(cfg, output_dir=tmp_path)

    assert "test_ensemble" not in summary
    assert summary["num_folds"] == 2


def test_skip_does_not_read_back_stale_metrics(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None
) -> None:
    import shutil

    image_dir, mask_dir = isic_fixture
    run_cv(_compose(image_dir, mask_dir), output_dir=tmp_path)
    assert (tmp_path / et.ENSEMBLE_RESULT_NAME).is_file()
    artifact_before = (tmp_path / et.ENSEMBLE_RESULT_NAME).read_text()

    # Rerun into the same dir after the test data is removed (the pinned config still points at it,
    # so this exercises a genuine "test data gone" skip, not a config override). The prior artifact
    # must not be read back into the rebuilt summary. The folds are already complete, so the removed
    # directory is not needed for (skipped) training.
    shutil.rmtree(image_dir)
    summary = run_cv(_compose(image_dir, mask_dir), output_dir=tmp_path)

    assert "test_ensemble" not in summary
    written = yaml.safe_load((tmp_path / "cv_summary.yaml").read_text())
    assert "test_ensemble" not in written
    # The on-disk artifact from the earlier run is left untouched.
    assert (tmp_path / et.ENSEMBLE_RESULT_NAME).read_text() == artifact_before


def test_original_resolution_scoring_and_mask_export(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_dir, mask_dir = isic_fixture
    _run_tiny_cv(image_dir, mask_dir, tmp_path)

    # Companion check: the letterbox inverse maps a non-square fixture image (24x20) back to its
    # original (H, W) = (20, 24).
    new_w, new_h, pad_left, pad_top = letterbox_geometry(24, 20, 64)
    grid = torch.zeros(1, 1, 64, 64)
    mapped = et._to_original_resolution(grid, (new_w, new_h, pad_left, pad_top), (20, 24))  # pyright: ignore[reportPrivateUsage]
    assert mapped.shape == (1, 1, 20, 24)

    # Scoring runs at original resolution: spy on the metric update and assert it receives
    # original-resolution tensors (20x24), not the 64x64 model grid.
    captured: list[tuple[int, int]] = []
    original_update = MetricCollection.update

    def spy_update(self: MetricCollection, *args: object, **kwargs: object) -> object:
        logits = args[0]
        assert isinstance(logits, torch.Tensor)
        captured.append((logits.shape[-2], logits.shape[-1]))
        return original_update(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(MetricCollection, "update", spy_update)

    masks_dir = tmp_path / "pred_masks"
    cfg = _compose(image_dir, mask_dir, f"save_predicted_masks_dir={masks_dir}")
    et.run_ensemble_test(cfg, output_dir=tmp_path)

    assert captured and all(shape == (20, 24) for shape in captured)

    # One original-resolution mask per fixture image, ISIC-named, binary {0, 255}, original size.
    saved = sorted(masks_dir.glob("*_segmentation.png"))
    assert len(saved) == 12
    with Image.open(saved[0]) as mask:
        assert mask.size == (24, 20)  # PIL (W, H) == original
        assert set(mask.getextrema()) <= {0, 255}


def test_mask_export_off_by_default(tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None) -> None:
    image_dir, mask_dir = isic_fixture
    _run_tiny_cv(image_dir, mask_dir, tmp_path)

    cfg = _compose(image_dir, mask_dir)
    assert cfg.get("save_predicted_masks_dir") is None
    metrics = et.run_ensemble_test(cfg, output_dir=tmp_path)

    assert set(metrics) == set(et.TEST_METRIC_KEYS)
    # No predicted masks written anywhere outside the fixture's own ground-truth mask directory.
    written = [p for p in tmp_path.rglob("*_segmentation.png") if mask_dir not in p.parents]
    assert written == []


def test_dataloader_geometry_uses_transform_image_size(
    isic_fixture: tuple[Path, Path], hydra_cleanup: None
) -> None:
    """Inverse geometry is derived from the eval transform's image_size, not cfg.image_size.

    A direct ``transforms.eval.image_size`` override (decoupled from the top-level ``image_size``)
    must drive the letterbox geometry, so the forward model grid and the inverse mapping agree.
    """
    image_dir, mask_dir = isic_fixture
    cfg = _compose(image_dir, mask_dir, "transforms.eval.image_size=48")
    assert cfg.image_size == 64  # decoupled from the transform's own image_size

    loader = et.build_test_dataloader(cfg)
    item = loader.dataset[0]  # type: ignore[index]
    # Fixture images are 24x20 (W x H); geometry must use the transform's 48, not cfg's 64.
    assert item["geom"] == letterbox_geometry(24, 20, 48)


def test_eval_transform_guard_rejects_augmentation(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_dir, mask_dir = isic_fixture
    monkeypatch.setattr(et, "find_fold_checkpoints", _stub_checkpoints)

    augmentations = (
        "transforms.eval.enable_d4=true",
        "transforms.eval.rotate_limit=15.0",
        "transforms.eval.brightness_limit=0.1",
        "transforms.eval.contrast_limit=0.1",
    )
    for override in augmentations:
        cfg = _compose(image_dir, mask_dir, override)
        with pytest.raises(et.EnsembleConfigError):
            et.evaluate_ensemble(cfg, tmp_path, torch.device("cpu"))


def test_standalone_uses_pinned_architecture(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None
) -> None:
    """The standalone run uses the pinned architecture, not the current invocation's.

    The CV is trained (pinned) with the default resnet18 UNet. Running the standalone evaluation with
    an incoming config that selects a *different* architecture (convnext-tiny) and image_size must
    still load the resnet18 checkpoints successfully — proving the pinned model/transforms win — while
    honoring the current invocation's (fixture) test directories.
    """
    image_dir, mask_dir = isic_fixture
    _run_tiny_cv(image_dir, mask_dir, tmp_path)

    incoming = _compose(image_dir, mask_dir, "model=unet_convnext_tiny", "image_size=384")
    # Would raise on load_state_dict if the convnext architecture leaked through the merge.
    metrics = et.run_ensemble_test(incoming, output_dir=tmp_path)
    assert set(metrics) == set(et.TEST_METRIC_KEYS)


def test_apply_eval_overrides_whitelist() -> None:
    pinned = OmegaConf.create(
        {
            "model": {"encoder_name": "resnet18"},
            "transforms": {"eval": {"image_size": 384}},
            "image_size": 384,
            "test_image_dir": "/pinned/img",
            "test_mask_dir": "/pinned/mask",
            "logger": {"name": "pinned"},
            "save_predicted_masks_dir": None,
            "data": {"batch_size": 16, "num_workers": 4, "pin_memory": False, "decode_size": 384},
            "trainer": {"accelerator": "gpu", "max_epochs": 50},
        }
    )
    incoming = OmegaConf.create(
        {
            "model": {"encoder_name": "convnext_tiny"},
            "transforms": {"eval": {"image_size": 64}},
            "image_size": 64,
            "test_image_dir": "/cur/img",
            "test_mask_dir": "/cur/mask",
            "logger": None,
            "save_predicted_masks_dir": "/cur/out",
            "data": {"batch_size": 1, "num_workers": 0, "pin_memory": True, "decode_size": 64},
            "trainer": {"accelerator": "cpu", "max_epochs": 1},
        }
    )

    merged = et._apply_eval_overrides(pinned, incoming)  # pyright: ignore[reportPrivateUsage]

    # Whitelisted evaluation/inference keys come from the current invocation.
    assert merged.test_image_dir == "/cur/img"
    assert merged.test_mask_dir == "/cur/mask"
    assert merged.logger is None
    assert merged.save_predicted_masks_dir == "/cur/out"
    assert merged.data.batch_size == 1
    assert merged.data.num_workers == 0
    assert merged.data.pin_memory is True
    assert merged.trainer.accelerator == "cpu"

    # Everything else stays pinned (architecture / transforms / image_size / other knobs).
    assert merged.model.encoder_name == "resnet18"
    assert merged.transforms.eval.image_size == 384
    assert merged.image_size == 384
    assert merged.data.decode_size == 384
    assert merged.trainer.max_epochs == 50


def test_apply_eval_overrides_keeps_pinned_when_key_absent() -> None:
    """A whitelisted key absent from the incoming config keeps the pinned value (not erased to None)."""
    pinned = OmegaConf.create(
        {
            "test_image_dir": "/pinned/img",
            "test_mask_dir": "/pinned/mask",
            "logger": {"name": "pinned"},
            "save_predicted_masks_dir": "/pinned/out",
            "data": {"batch_size": 16, "num_workers": 4, "pin_memory": False},
            "trainer": {"accelerator": "gpu"},
        }
    )
    # Incoming overrides only the test dirs; every other whitelisted key is absent.
    incoming = OmegaConf.create({"test_image_dir": "/cur/img", "test_mask_dir": "/cur/mask"})

    merged = et._apply_eval_overrides(pinned, incoming)  # pyright: ignore[reportPrivateUsage]

    assert merged.test_image_dir == "/cur/img"
    assert merged.test_mask_dir == "/cur/mask"
    # Absent keys retain pinned values rather than being erased to None.
    assert merged.logger == {"name": "pinned"}
    assert merged.save_predicted_masks_dir == "/pinned/out"
    assert merged.data.batch_size == 16
    assert merged.trainer.accelerator == "gpu"


def test_validation_summary_survives_fatal_ensemble_error(
    tmp_path: Path, isic_fixture: tuple[Path, Path], hydra_cleanup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_dir, mask_dir = isic_fixture

    def boom(*args: object, **kwargs: object) -> dict[str, float]:
        raise RuntimeError("unexpected ensemble failure")

    monkeypatch.setattr(et, "evaluate_ensemble", boom)

    with pytest.raises(RuntimeError, match="unexpected ensemble failure"):
        run_cv(_compose(image_dir, mask_dir), output_dir=tmp_path)

    # The validation-only summary was written before the (fatal) ensemble step.
    written = yaml.safe_load((tmp_path / "cv_summary.yaml").read_text())
    assert "overall" in written
    assert "test_ensemble" not in written
