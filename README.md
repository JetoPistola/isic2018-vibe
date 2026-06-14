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

### Using real ISIC 2018 data later

The data module is dataset-agnostic. To train on real data, add a `Dataset` whose items
match the `{"image": [C, H, W], "mask": [1, H, W]}` contract (reading image/mask files
from disk) and a `configs/data/isic2018.yaml` pointing the `dataset` `_target_` at it;
then run `uv run isic2018-train data=isic2018`. The transform config and everything
downstream stay unchanged.

The data module calls the dataset factory per split as
`dataset(length=..., seed=..., transform=...)`, so a real dataset should accept (or ignore,
e.g. via `**kwargs`) those keyword arguments — `transform` is required; `length`/`seed` are
meaningful for the synthetic generator and can be ignored by a file-backed dataset.

See [docs/coding-standards.md](docs/coding-standards.md) for project
conventions.
