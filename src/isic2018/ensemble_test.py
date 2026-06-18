"""Logit-averaging ensemble evaluation of the cross-validation checkpoints on the test set.

After K-fold cross-validation produces K fold checkpoints, this module evaluates them as a single
ensemble: for each test image the K models' logits are averaged, the averaged prediction is mapped
back to the image's **original resolution** (inverting the eval transform's aspect-preserving
letterbox), and the segmentation metrics (Dice / IoU / ISIC score) are computed against the
full-resolution ground-truth mask — matching the official ISIC scoring convention. Only the ensemble
result is produced; per-model test metrics are not.

The evaluation runs two ways:

- ``isic2018-ensemble-test`` (this module's console script), pointed at a completed cross-validation
  run directory via ``hydra.run.dir=<cv_run_dir>``. It loads that run's pinned ``crossval_config.yaml``
  for the architecture/transforms and re-applies only evaluation-time settings (test directories,
  logger, mask export, and inference loader/device knobs) from the current invocation.
- Automatically at the end of ``isic2018-crossval`` (see :mod:`isic2018.cross_validate`), which calls
  :func:`evaluate_ensemble` directly and folds the metrics into the cross-validation summary.

Optionally (off by default) the ensemble's original-resolution predicted masks are written to a
directory as ``<stem>_segmentation.png`` (ISIC naming, ``{0, 255}``).

Like ``cross_validate.py``, the ``configs/`` directory lives at the repo root, so the console script
is supported only from a repository checkout.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from isic2018.data.isic_dataset import list_isic_samples
from isic2018.data.transforms import SegmentationTransform, letterbox_geometry
from isic2018.device import detect_device, register_device_resolver
from isic2018.logging_utils import setup_logging
from isic2018.models.lit_module import LitSegmentation

# The device-profile resolver must be registered before Hydra composes the config (the defaults
# list references ${detect_device:}); registering at import is early enough for @hydra.main.
register_device_resolver()

CONFIG_PATH = "../../configs"
CONFIG_DIR = (Path(__file__).parent / CONFIG_PATH).resolve()

# Pinned cross-validation config snapshot (written by cross_validate.run_cv) and this module's
# own metrics artifact, both under the run directory.
CONFIG_SNAPSHOT_NAME = "crossval_config.yaml"
ENSEMBLE_RESULT_NAME = "ensemble_test.yaml"

# The metric keys produced by LitSegmentation.test_metrics (prefix "test/").
TEST_METRIC_KEYS = ("test/dice", "test/iou", "test/isic_score")

# Evaluation/inference-only keys re-applied from the current invocation onto the pinned config in
# the standalone path. Everything else (model, transforms, image_size, ...) stays pinned so the
# architecture and preprocessing match the trained checkpoints.
_EVAL_OVERRIDE_KEYS = (
    "test_image_dir",
    "test_mask_dir",
    "logger",
    "save_predicted_masks_dir",
    "data.batch_size",
    "data.num_workers",
    "data.pin_memory",
    "trainer.accelerator",
)

# Sentinel distinguishing "key absent in the incoming config" (keep the pinned value) from "key
# present with value None" (e.g. logger=none — apply the None override).
_MISSING = object()

log = logging.getLogger(__name__)


class TestDataUnavailableError(Exception):
    """Raised when the test set cannot be located (unconfigured/unresolvable/missing dirs or data).

    Narrowly raised only at the test-sample-discovery step so the auto-run wrapper can treat it as an
    optional-reporting skip without absorbing unrelated file errors from later in the pass.
    """


class EnsembleCheckpointError(Exception):
    """Raised when a fold's best checkpoint cannot be identified (missing dir or not exactly one)."""


class EnsembleConfigError(Exception):
    """Raised when the eval transform is unsupported for original-resolution inverse mapping."""


def find_fold_checkpoints(output_dir: Path, num_folds: int) -> list[Path]:
    """Return the best checkpoint per fold: the single non-``last.ckpt`` file in ``fold_i/checkpoints``.

    With ``ModelCheckpoint(save_top_k=1, save_last=True)`` each fold's checkpoint directory holds
    exactly the monitor-best checkpoint plus ``last.ckpt``, so the best is unambiguous. Raises
    :class:`EnsembleCheckpointError` if a fold directory is missing or does not contain exactly one
    such checkpoint.
    """
    checkpoints: list[Path] = []
    for fold in range(num_folds):
        ckpt_dir = output_dir / f"fold_{fold}" / "checkpoints"
        if not ckpt_dir.is_dir():
            raise EnsembleCheckpointError(f"Fold {fold}: checkpoint directory not found: {ckpt_dir}")
        candidates = sorted(p for p in ckpt_dir.glob("*.ckpt") if p.name != "last.ckpt")
        if len(candidates) != 1:
            raise EnsembleCheckpointError(
                f"Fold {fold}: expected exactly one best checkpoint in {ckpt_dir} (excluding "
                f"last.ckpt), found {len(candidates)}: {[p.name for p in candidates]}"
            )
        checkpoints.append(candidates[0])
    return checkpoints


def _resolve_test_dirs(cfg: DictConfig) -> tuple[Path, Path]:
    """Resolve ``test_image_dir``/``test_mask_dir``, translating absence/failure to a dedicated error.

    Reads via ``cfg.get`` (so a legacy pinned config lacking the keys yields ``None`` rather than
    ``KeyError``) and scopes the ``InterpolationResolutionError`` translation to just this resolution,
    so an interpolation bug elsewhere (transforms/model instantiation) is never masked as a skip.
    """
    try:
        image_dir = cfg.get("test_image_dir")
        mask_dir = cfg.get("test_mask_dir")
    except InterpolationResolutionError as exc:
        raise TestDataUnavailableError(f"test directory interpolation could not be resolved: {exc}") from exc
    if image_dir is None or mask_dir is None:
        raise TestDataUnavailableError("test_image_dir/test_mask_dir are not configured; cannot run the ensemble test.")
    return Path(image_dir), Path(mask_dir)


def _check_eval_transform(transform: Any) -> SegmentationTransform:
    """Require a non-augmenting :class:`SegmentationTransform`; raise :class:`EnsembleConfigError` otherwise.

    The original-resolution inverse mapping assumes the deterministic resize+pad geometry of
    :class:`SegmentationTransform` with no augmentation: spatial augmentation (``enable_d4`` /
    ``rotate_limit``) would change the padded content box, and photometric augmentation
    (``brightness_limit`` / ``contrast_limit``) would make scoring stochastic. Fail fast rather than
    score against the wrong geometry or a random transform.
    """
    if not isinstance(transform, SegmentationTransform):
        raise EnsembleConfigError(
            "Ensemble test requires transforms.eval to be a SegmentationTransform (the geometry the "
            f"original-resolution inverse mapping assumes), got {type(transform).__name__}."
        )
    if transform.enable_d4 or transform.rotate_limit != 0.0:
        raise EnsembleConfigError(
            "Ensemble test requires transforms.eval to have spatial augmentation disabled "
            "(enable_d4=false, rotate_limit=0); the original-resolution inverse mapping is invalid "
            "otherwise."
        )
    if transform.brightness_limit != 0.0 or transform.contrast_limit != 0.0:
        raise EnsembleConfigError(
            "Ensemble test requires transforms.eval to have photometric augmentation disabled "
            "(brightness_limit=0, contrast_limit=0); test scoring must be deterministic."
        )
    return transform


class _EnsembleTestDataset(Dataset[dict[str, Any]]):
    """Yields the model-input tensor plus the full-resolution ground truth and letterbox geometry.

    Unlike :class:`~isic2018.data.isic_dataset.ISICDataset` (which returns the resized mask), this
    dataset keeps the **original-resolution** ground-truth mask so metrics can be scored at original
    resolution. Images are decoded at full resolution (no draft hint) so the forward letterbox
    geometry, the ground-truth resolution, and the inverse mapping stay mutually exact.
    """

    def __init__(self, samples: Sequence[tuple[Path, Path]], transform: SegmentationTransform, image_size: int) -> None:
        self.samples = list(samples)
        self.transform = transform
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as image_file, Image.open(mask_path) as mask_file:
            image_rgb = image_file.convert("RGB")
            mask_l = mask_file.convert("L")
            image_w, image_h = image_rgb.size
            mask_w, mask_h = mask_l.size
            if (image_w, image_h) != (mask_w, mask_h):
                raise ValueError(
                    f"Image/mask size mismatch for {image_path.name}: image {image_w}x{image_h}, "
                    f"mask {mask_w}x{mask_h}; original-resolution scoring requires matching sizes."
                )
            tensors = self.transform(image_rgb, mask_l)
            mask_array = np.asarray(mask_l, dtype=np.float32)
        # torch.from_numpy is typed with an unknown ndarray parameter; the result is a Tensor.
        mask = (torch.from_numpy(mask_array).unsqueeze(0) > 0.5).float()  # pyright: ignore[reportUnknownMemberType]
        return {
            "image": tensors["image"],
            "mask": mask,
            "geom": letterbox_geometry(image_w, image_h, self.image_size),
            "orig_size": (image_h, image_w),
            "stem": image_path.stem,
        }


def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack the fixed-size model inputs; keep variable-size masks/geometry/stems as per-sample lists."""
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "mask": [item["mask"] for item in batch],
        "geom": [item["geom"] for item in batch],
        "orig_size": [item["orig_size"] for item in batch],
        "stem": [item["stem"] for item in batch],
    }


def build_test_dataloader(cfg: DictConfig) -> DataLoader[dict[str, Any]]:
    """Build the original-resolution test dataloader from ``cfg`` (resolving the test dirs)."""
    image_dir, mask_dir = _resolve_test_dirs(cfg)
    try:
        samples = list_isic_samples(image_dir, mask_dir)
    except FileNotFoundError as exc:
        raise TestDataUnavailableError(str(exc)) from exc
    transform = _check_eval_transform(instantiate(cfg.transforms.eval))
    # Geometry source is the transform's own image_size (the grid the model input is actually
    # produced on), not cfg.image_size, so a direct transforms.eval.image_size override can never
    # desync the forward letterbox from the inverse mapping.
    dataset = _EnsembleTestDataset(samples, transform, transform.image_size)
    data_cfg = cfg.data
    return DataLoader(
        dataset,
        batch_size=int(data_cfg.batch_size),
        shuffle=False,
        num_workers=int(data_cfg.num_workers),
        pin_memory=bool(data_cfg.pin_memory),
        persistent_workers=False,
        collate_fn=_collate,
    )


def load_ensemble_modules(cfg: DictConfig, checkpoints: Sequence[Path], device: torch.device) -> list[LitSegmentation]:
    """Reconstruct one ``LitSegmentation`` per checkpoint and load its weights, on ``device`` in eval mode.

    The model is reconstructed with ``encoder_weights=None`` (overriding the training value, typically
    ``imagenet``): the checkpoint ``state_dict`` overwrites every weight including the encoder, so
    instantiating pretrained weights would only trigger a pointless ImageNet download/cache lookup
    (which could fail offline).
    """
    modules: list[LitSegmentation] = []
    for ckpt_path in checkpoints:
        model = instantiate(cfg.model, encoder_weights=None)
        loss = instantiate(cfg.loss)
        optimizer = instantiate(cfg.optimizer)
        scheduler = instantiate(cfg.scheduler) if cfg.get("scheduler") is not None else None
        module: LitSegmentation = instantiate(
            cfg.module, model=model, loss=loss, optimizer=optimizer, scheduler=scheduler
        )
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)["state_dict"]
        module.load_state_dict(state_dict)
        module.eval()
        module.to(device)
        modules.append(module)
    return modules


def _to_original_resolution(
    avg_logits: torch.Tensor, geom: tuple[int, int, int, int], orig_size: tuple[int, int]
) -> torch.Tensor:
    """Invert the letterbox: crop the padded content box, then resize to the original ``(H, W)``.

    ``avg_logits`` is a single image's ``[1, 1, S, S]`` averaged logits on the model grid; returns
    ``[1, 1, H, W]`` logits at the original resolution.
    """
    new_w, new_h, pad_left, pad_top = geom
    cropped = avg_logits[:, :, pad_top : pad_top + new_h, pad_left : pad_left + new_w]
    return F.interpolate(cropped, size=orig_size, mode="bilinear", align_corners=False)


def _save_mask(orig_logits: torch.Tensor, threshold: float, path: Path) -> None:
    """Write a binarized original-resolution prediction as an ISIC ``{0, 255}`` ``L``-mode PNG."""
    pred = (torch.sigmoid(orig_logits) >= threshold).squeeze().to(torch.uint8).cpu().numpy() * np.uint8(255)
    Image.fromarray(pred, mode="L").save(path)


def evaluate_ensemble(
    cfg: DictConfig,
    output_dir: Path,
    device: torch.device,
    save_masks_dir: str | Path | None = None,
) -> dict[str, float]:
    """Evaluate the logit-averaging ensemble at original resolution; return the ``test/*`` metrics.

    Averages the K models' logits on the model grid (running sum / K), maps each image's averaged
    prediction back to its original resolution, and accumulates per-image metrics against the
    full-resolution ground truth. When ``save_masks_dir`` is set, also writes each prediction as
    ``<stem>_segmentation.png`` (created if needed; relative paths resolve against the process cwd).

    Raises :class:`TestDataUnavailableError` (test dirs unconfigured/unresolvable/missing/empty),
    :class:`EnsembleCheckpointError` (checkpoint layout), and :class:`EnsembleConfigError` (unsupported
    eval transform). All other errors propagate.
    """
    output_dir = Path(output_dir)
    checkpoints = find_fold_checkpoints(output_dir, int(cfg.num_folds))
    loader = build_test_dataloader(cfg)
    modules = load_ensemble_modules(cfg, checkpoints, device)

    metrics = modules[0].test_metrics
    metrics.reset()
    metrics.to(device)
    threshold = float(modules[0].threshold)

    save_dir = Path(save_masks_dir).resolve() if save_masks_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            summed: torch.Tensor | None = None
            for module in modules:
                logits = module(images)
                summed = logits if summed is None else summed + logits
            assert summed is not None  # at least one fold checkpoint always exists
            avg_logits = summed / len(modules)

            for i in range(images.shape[0]):
                orig_logits = _to_original_resolution(avg_logits[i : i + 1], batch["geom"][i], batch["orig_size"][i])
                target = batch["mask"][i].unsqueeze(0).to(device)
                metrics.update(orig_logits, target)
                if save_dir is not None:
                    _save_mask(orig_logits, threshold, save_dir / f"{batch['stem'][i]}_segmentation.png")

    return {key: float(value) for key, value in metrics.compute().items()}


def select_inference_device(cfg: DictConfig) -> torch.device:
    """Pick the inference device: force CPU only when ``trainer.accelerator == "cpu"``, else auto-detect.

    Every non-``cpu`` accelerator (``auto``/``mps``/``gpu``/``cuda``) falls through to the same
    CUDA > MPS > CPU detection as the device profile, so production uses the best available device
    while tests that pin ``trainer.accelerator=cpu`` stay host-independent.
    """
    trainer_cfg = cfg.get("trainer")
    accelerator = trainer_cfg.get("accelerator") if trainer_cfg is not None else None
    if accelerator == "cpu":
        return torch.device("cpu")
    profile = detect_device()
    if profile == "gpu":
        return torch.device("cuda")
    if profile == "mps":
        return torch.device("mps")
    return torch.device("cpu")


def cv_group_id(cfg: DictConfig, output_dir: Path) -> str:
    """W&B group id for the run dir, replicating ``cross_validate._cv_group_id``.

    Kept here (rather than imported) so this module never imports ``cross_validate``; the form is
    identical so the ``ensemble-test`` run groups with the cross-validation runs.
    """
    return f"{cfg.get('task_name', 'isic2018-cv')}-cv-{output_dir.name}"


def _log_metrics_to_wandb(cfg: DictConfig, output_dir: Path, metrics: dict[str, float]) -> None:
    """Record the ensemble metrics on a grouped ``ensemble-test`` W&B run (no-op if logging disabled)."""
    if cfg.get("logger") is None:
        return
    logger = instantiate(cfg.logger, name="ensemble-test", group=cv_group_id(cfg, output_dir), save_dir=str(output_dir))
    for key, value in metrics.items():
        logger.experiment.summary[f"test_ensemble/{key.removeprefix('test/')}"] = value
    logger.experiment.finish()


def _apply_eval_overrides(pinned_cfg: DictConfig, incoming_cfg: DictConfig) -> DictConfig:
    """Return the pinned config with only the evaluation-time keys taken from the current invocation.

    A narrow per-key ``OmegaConf.update`` (not a wholesale merge): architecture, transforms, and
    training/data knobs stay pinned (so they match the trained checkpoints) while the test set,
    logger, mask export, and inference loader/device knobs come from this invocation.
    """
    merged = pinned_cfg.copy()
    for key in _EVAL_OVERRIDE_KEYS:
        value = OmegaConf.select(incoming_cfg, key, default=_MISSING)
        # Absent in the incoming config -> keep the pinned value; present-but-None (e.g. logger=none)
        # -> apply the None override. Only an actually-supplied key overrides the pinned value.
        if value is _MISSING:
            continue
        OmegaConf.update(merged, key, value, merge=False, force_add=True)
    return merged


def run_ensemble_test(cfg: DictConfig, output_dir: Path | None = None) -> dict[str, float]:
    """Standalone ensemble evaluation of a completed cross-validation run; return the ``test/*`` metrics.

    ``output_dir`` defaults to the Hydra run directory; it is exposed so the pipeline can be driven
    in-process (e.g. by tests) without an active Hydra run. When the run dir holds a pinned
    ``crossval_config.yaml``, the architecture/transforms come from it while evaluation-time settings
    come from this invocation (see :func:`_apply_eval_overrides`). Fails loudly (no skip) on missing
    test data or checkpoints.
    """
    if output_dir is None:
        output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir = Path(output_dir)

    snapshot_path = output_dir / CONFIG_SNAPSHOT_NAME
    if snapshot_path.exists():
        pinned = OmegaConf.load(snapshot_path)
        assert isinstance(pinned, DictConfig)
        cfg = _apply_eval_overrides(pinned, cfg)

    setup_logging(level=cfg.get("log_level", "INFO"), log_file=output_dir / "ensemble_test.log")

    device = select_inference_device(cfg)
    log.info("Running ensemble test on %d folds (device=%s)", int(cfg.num_folds), device)
    metrics = evaluate_ensemble(cfg, output_dir, device, save_masks_dir=cfg.get("save_predicted_masks_dir"))

    (output_dir / ENSEMBLE_RESULT_NAME).write_text(yaml.safe_dump(metrics, sort_keys=False))
    log.info("Ensemble test metrics (original resolution): %s", metrics)
    _log_metrics_to_wandb(cfg, output_dir, metrics)
    return metrics


@hydra.main(config_path=str(CONFIG_DIR), config_name="crossval", version_base=None)
def _hydra_main(cfg: DictConfig) -> None:
    run_ensemble_test(cfg)


def main() -> None:
    """Console-script entrypoint with a friendly check for the configs directory."""
    if not CONFIG_DIR.is_dir():
        raise SystemExit(
            f"Config directory not found at {CONFIG_DIR}.\n"
            "isic2018-ensemble-test must be run from a repository checkout (the Hydra configs are "
            "not packaged into the installed wheel)."
        )
    _hydra_main()


if __name__ == "__main__":
    main()
