# isic2018

ISIC 2018 skin-lesion project.

## Getting started

This project uses [uv](https://docs.astral.sh/uv/) for environment and
dependency management.

```bash
uv sync                    # create the virtual environment and install deps
uv run pre-commit install  # enable git pre-commit hooks
```

## Common commands

```bash
uv run ruff check .                  # lint
uv run ruff format .                 # format
uv run pyright                       # strict type check
uv run pytest                        # run tests
uv run pre-commit run --all-files    # run all pre-commit hooks
```

## Training

The training pipeline uses [PyTorch Lightning](https://lightning.ai/) and
[Hydra](https://hydra.cc/). It currently trains on a **synthetic** dataset
(`FakeISICDataset`) behind a real `LightningDataModule`, so the full machinery —
model, BCE+Dice loss, Dice/IoU/ISIC metrics, augmentations, logging — runs
end-to-end without real data.

```bash
uv run isic2018-train                       # default run (offline W&B, auto device)
```

The default run is fully offline (no W&B login, no pretrained-weight download) and
finishes in a couple of minutes on a MacBook M4. For a near-instant smoke run:

```bash
uv run isic2018-train trainer=fast_dev_run image_size=64
```

> The `isic2018-train` console script must be run from a **repository checkout** — the
> Hydra configs in `configs/` are not packaged into the installed wheel.

### Common overrides

```bash
# resolution / batch size / epochs
uv run isic2018-train image_size=256 data.batch_size=4 trainer.max_epochs=20

# device profile is auto-selected (CUDA / MPS / CPU); to fully force CPU, pin both the
# profile and the execution device (see "Device auto-selection")
uv run isic2018-train device=cpu trainer.accelerator=cpu

# model: resnet18-encoder UNet (default, `unet_resnet18`) or a heavier ConvNeXt-Tiny variant
uv run isic2018-train model=unet_convnext_tiny

# pretrained ImageNet encoder weights (downloads on first use)
uv run isic2018-train model.encoder_weights=imagenet

# Weights & Biases: offline (default) -> online cloud tracking
uv run isic2018-train logger.mode=online
# or disable experiment logging entirely (console/file logging stays on)
uv run isic2018-train logger=none

# learning-rate scheduler defaults to cosine annealing; disable it with scheduler=none
uv run isic2018-train scheduler=none
```

### Cross-validation on real ISIC 2018 data

`isic2018-crossval` trains K models with K-fold cross-validation on the **real** ISIC 2018
Task 1 **training** split. It uses only the training images — the official ISIC
validation/test splits are never touched; each fold trains on `(K-1)/K` of the training
images and validates on the held-out `1/K` fold.

It expects the real data under `data/` (git-ignored), run from a repository checkout:

```text
data/ISIC2018_Task1-2_Training_Input/      # ISIC_*.jpg images
data/ISIC2018_Task1_Training_GroundTruth/  # ISIC_*_segmentation.png masks
```

```bash
uv run isic2018-crossval                       # 5-fold CV, online W&B
```

Unlike the synthetic single-run defaults, cross-validation is tuned for real training: it
defaults to a pretrained ImageNet `resnet18` encoder (downloads on first use), the CPU/MPS
baseline `batch_size=16` (the auto-selected `gpu` profile raises this to `32` with a sqrt-scaled
`lr`; see [Device auto-selection](#device-auto-selection)), and `trainer.max_epochs=50`. Override
any of these on the command line as needed.

Per-epoch loss/metrics stream to Weights & Biases during each fold; every fold's W&B run
summary is set from its best checkpoint; and a final per-fold + overall-mean summary is
written to `cv_summary.yaml` (in the run dir), logged to the console, and recorded in a
grouped `cv-summary` W&B run. Fold checkpoints are kept under per-fold subdirectories.

#### Ensemble test on the official test set

After all folds complete, the K best fold checkpoints are evaluated as a single
**logit-averaging ensemble** on the official ISIC 2018 Task 1 **test** split
(`data/ISIC2018_Task1-2_Test_Input` + `data/ISIC2018_Task1_Test_GroundTruth`): per image the K
models' logits are averaged and the prediction is scored at the image's **original resolution**
(the eval transform's aspect-preserving letterbox is inverted), matching the official ISIC scoring.
Only the ensemble result is produced — per-model test metrics are not. The metrics
(`test/dice`, `test/iou`, `test/isic_score`) are appended to the console summary, written into
`cv_summary.yaml` under a `test_ensemble` section, recorded on the `cv-summary` W&B run, and saved
to `ensemble_test.yaml`. The test step is skipped (with a warning, leaving the validation results
intact) when the test data is absent; set `run_ensemble_test=false` to skip it explicitly.

```bash
# disable the automatic ensemble test
uv run isic2018-crossval run_ensemble_test=false

# point at a different test set
uv run isic2018-crossval test_image_dir=/path/to/images test_mask_dir=/path/to/masks

# also export the ensemble's original-resolution predicted masks (off by default)
uv run isic2018-crossval save_predicted_masks_dir=outputs/ensemble_masks
```

The same evaluation can be run standalone against a **completed** cross-validation run directory:

```bash
uv run isic2018-ensemble-test hydra.run.dir=outputs/2026-06-16/12-00-00
```

Here `hydra.run.dir` is the cross-validation run directory being evaluated (its checkpoints and
pinned `crossval_config.yaml`). The **architecture and transforms come from that pinned config**,
while the **`logger`, `test_image_dir`/`test_mask_dir`, `save_predicted_masks_dir`, and
inference-only loader/device knobs (`data.batch_size`/`num_workers`/`pin_memory`,
`trainer.accelerator`) come from the current invocation** — so the test set, logging, mask export,
and inference batch/device are chosen at evaluation time. Unlike the auto-run, a standalone run
**fails loudly** if the test data or checkpoints are missing. Predicted masks are written as
`<stem>_segmentation.png` ({0,255}); a relative `save_predicted_masks_dir` resolves against the
launch directory. As with restarts, because `crossval_config.yaml` is saved unresolved, run the
standalone script from the **same working directory** as the original run (or pass explicit
`test_image_dir`/`test_mask_dir`). Inference uses the auto-detected accelerator unless
`trainer.accelerator=cpu` forces CPU.

When W&B is enabled, each epoch also logs `num_val_images` validation prediction overlays
(default 6) under the `val/predictions` key — the input image with ground-truth and
predicted masks overlaid. A fixed set of validation images is used per fold (deterministic,
so the same images are comparable across epochs and reruns). Set `num_val_images=0` to
disable image logging.

> **W&B is online by default** here (the user-requested behavior), so it needs credentials
> (`wandb login` or `WANDB_API_KEY`). Without them, run offline or disable logging:

```bash
# number of folds / resolution / batch size / epochs
uv run isic2018-crossval num_folds=5 image_size=384 data.batch_size=4 trainer.max_epochs=20

# number of validation prediction overlays logged to W&B each epoch (0 disables)
uv run isic2018-crossval num_val_images=8

# offline W&B (local run files, no network) or disable experiment logging entirely
uv run isic2018-crossval logger.mode=offline
uv run isic2018-crossval logger=none
```

#### Resuming an interrupted run

Cross-validation is restartable. If a run is interrupted, re-run it into the **same** output
directory to continue from where it stopped:

```bash
uv run isic2018-crossval hydra.run.dir=outputs/2026-06-16/12-00-00
```

The unit of restart is the fold: completed folds are skipped (each writes a
`fold_{i}/fold_result.yaml` marker when it finishes), and a fold interrupted mid-training
resumes from its `fold_{i}/checkpoints/last.ckpt`. Each fold's existing W&B run is continued
rather than duplicated.

The configuration is pinned from the original run via the `crossval_config.yaml` snapshot
written on the first run, so on a restart **every override other than `hydra.run.dir` is
ignored** — changing e.g. `logger=none`, `num_folds`, or data paths on the resume command has
no effect. To change configuration, start a new run. Note that `crossval_config.yaml` (not
Hydra's `.hydra/config.yaml`, which still reflects the restart invocation's overrides) is the
authoritative pinned config.

Two caveats, both fine under normal use: a restart must be launched from the **same working
directory** as the original run (data paths and the run dir resolve from the launch
directory); and a fold's per-fold W&B `best/*` summary fields are best-effort across an
interruption (if a fold is interrupted in the narrow window after its result marker is written
but before its W&B summary is set, the resumed run skips that fold and leaves its W&B summary
unset — the authoritative `cv_summary.yaml`/`fold_result.yaml` are unaffected).

### Device auto-selection

Two independent things are selected automatically from the available hardware:

- **Execution device** — `trainer.accelerator=auto` picks CUDA, Apple MPS, or CPU at
  `Trainer` init.
- **Device profile** — a `configs/device/` group (`cpu`, `mps`, `gpu`) selected via
  `- device: ${detect_device:}`, which detects hardware with the same CUDA > MPS > CPU
  priority. The profile sets training knobs appropriate to the device:
  - `cpu`/`mps` (identical today): `precision=32` (MPS-safe), 4 dataloader workers, no
    `pin_memory`, and the baseline `batch_size`/`lr` (16 / `1e-3` for cross-validation).
  - `gpu`: `precision=bf16-mixed`, 16 workers, `pin_memory=true`, TF32 matmul
    (`float32_matmul_precision=high`), and a larger `batch_size=32` with a sqrt-scaled
    `lr=1.5e-3`. This profile assumes a **BF16-capable CUDA GPU** (Ampere/Hopper, e.g.
    Lambda A100/H100); on an older CUDA GPU override `trainer.precision` (e.g.
    `trainer.precision=16-mixed` or `=32`). The GPU `batch_size`/`lr` are a starting point
    following the square-root scaling rule for AdamW — retune if you change the batch size.

Both entrypoints default to a **cosine-annealing LR schedule** (`CosineAnnealingLR` over
`trainer.max_epochs`); disable it with `scheduler=none`.

`device=` (the profile) and `trainer.accelerator=` (the execution device) are independent:
forcing `trainer.accelerator=cpu` on a CUDA host still selects the `gpu` profile, and
`device=cpu` alone does not change where training runs. To **fully force CPU**, pass both:
`device=cpu trainer.accelerator=cpu`. Force a profile with `device=<cpu|mps|gpu>`. Automated
tests run on CPU only; to confirm auto-selection, run `uv run isic2018-train --cfg job` and
inspect the resolved `trainer.precision` / `data.*`, or run a job and check the logged
accelerator/device.

On a cross-validation restart, the pinned config snapshot reuses the original run's device
profile — including its `batch_size`, `lr`, and `precision` — and does **not** re-detect
hardware (see [Resuming an interrupted run](#resuming-an-interrupted-run)).

### Artifacts and experiment tracking

Each run writes to a timestamped Hydra directory under `outputs/` (git-ignored),
including the resolved config (`config_resolved.yaml`), a `train.log` file, checkpoints,
and — when W&B is `offline`/`online` — the local `wandb/` run files (under the run's
`save_dir`). A repo-root `wandb/` and `checkpoints/` are git-ignored as a fallback.

The cross-validation run dir additionally holds the restart artifacts (see
[Resuming an interrupted run](#resuming-an-interrupted-run)): a `crossval_config.yaml` config
snapshot and, per fold, `fold_{i}/fold_result.yaml`, `fold_{i}/checkpoints/last.ckpt`, and
`fold_{i}/wandb_run_id.txt`. After a successful ensemble test it also holds `ensemble_test.yaml`
(the ensemble's original-resolution test metrics).

### Real vs. synthetic data

A real file-backed dataset already exists: `isic2018.data.isic_dataset.ISICDataset` reads
ISIC image/mask files from disk and yields the same
`{"image": [C, H, W], "mask": [1, H, W]}` contract as the synthetic dataset. It is used by
the cross-validation path (`isic2018-crossval`, see above) via
`ISICCrossValDataModule`.

The single-run `isic2018-train` path still defaults to the **synthetic** `FakeISICDataset`
so it runs end-to-end with no real data. To point a single training run at the real dataset
instead, add a `configs/data/*.yaml` wiring `ISICDataModule.dataset` at `ISICDataset` (or a
fold-free wrapper) and select it with `data=...`; the transform config and everything
downstream stay unchanged.

See [docs/coding-standards.md](docs/coding-standards.md) for project
conventions.
