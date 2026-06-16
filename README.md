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

# device is auto-selected (CUDA / MPS / CPU); force CPU if needed
uv run isic2018-train trainer.accelerator=cpu

# pretrained ImageNet encoder weights (downloads on first use)
uv run isic2018-train model.encoder_weights=imagenet

# Weights & Biases: offline (default) -> online cloud tracking
uv run isic2018-train logger.mode=online
# or disable experiment logging entirely (console/file logging stays on)
uv run isic2018-train logger=none

# swap learning-rate scheduler
uv run isic2018-train scheduler=cosine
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
defaults to a pretrained ImageNet `resnet18` encoder (downloads on first use), `batch_size=16`,
and `trainer.max_epochs=25`. Override any of these on the command line as needed.

Per-epoch loss/metrics stream to Weights & Biases during each fold; every fold's W&B run
summary is set from its best checkpoint; and a final per-fold + overall-mean summary is
written to `cv_summary.yaml` (in the run dir), logged to the console, and recorded in a
grouped `cv-summary` W&B run. Fold checkpoints are kept under per-fold subdirectories.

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

`trainer.accelerator=auto` picks CUDA, Apple MPS, or CPU automatically. Automated
tests run on CPU only; to confirm GPU/MPS selection, run `uv run isic2018-train` and
check the logged accelerator/device (override with `trainer.accelerator=cpu` to force
CPU). Precision defaults to `32`, which is MPS-safe.

### Artifacts and experiment tracking

Each run writes to a timestamped Hydra directory under `outputs/` (git-ignored),
including the resolved config (`config_resolved.yaml`), a `train.log` file, checkpoints,
and — when W&B is `offline`/`online` — the local `wandb/` run files (under the run's
`save_dir`). A repo-root `wandb/` and `checkpoints/` are git-ignored as a fallback.

The cross-validation run dir additionally holds the restart artifacts (see
[Resuming an interrupted run](#resuming-an-interrupted-run)): a `crossval_config.yaml` config
snapshot and, per fold, `fold_{i}/fold_result.yaml`, `fold_{i}/checkpoints/last.ckpt`, and
`fold_{i}/wandb_run_id.txt`.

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
