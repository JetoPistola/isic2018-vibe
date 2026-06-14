# Plan: Lightning + Hydra Segmentation Training Skeleton (Synthetic Data)

## Goal

Stand up a modern, configurable PyTorch training pipeline for ISIC 2018 skin-lesion
segmentation that runs end-to-end on **synthetic data**. The objective is to prove the
machinery works in principle — model, loss, metrics, augmentations, logging, and the
train loop — so that swapping in the real ISIC 2018 dataset later is a config/dataset
change, not a rewrite.

Concretely the deliverable must:

- Use **PyTorch Lightning** for the training loop.
- Use **Hydra** for configuration, preferring `_target_` instantiation for swappable
  components (architecture, loss, optimizer, dataset, transforms, logger, callbacks).
- Run on **CUDA GPU, Apple MPS, and CPU**, selected automatically.
- Default to an architecture light enough to train **reasonably fast on a MacBook M4**.
- Use a **BCE + Dice** loss with configurable weights, swappable for other losses.
- Report **Dice**, **IoU**, and the **ISIC score** = `mean(iou if iou >= 0.65 else 0.0)`
  over images.
- Provide a **fake dataset** behind a **real `LightningDataModule`**.
- Apply **D4** symmetry, **mild rotation**, and **mild brightness/contrast** augmentations.
- Resize inputs to **384×384 (configurable)**.
- Track experiments with **Weights & Biases**.
- Log to **file and stdout** using `logging` + `rich`.

Non-goals: downloading/processing real ISIC data, training to convergence, distributed
/ multi-GPU training, inference/serving, hyperparameter sweeps (Hydra multirun remains
available but is not a deliverable here).

## Background / Current State

The repository is a clean scaffold:

- `src/isic2018/__init__.py` exposes `__version__` only.
- `tests/test_smoke.py` asserts `__version__` is a `str`.
- Tooling: `uv` (lockfile committed), `ruff` (line length 120), **Pyright strict**,
  `pytest`. Python 3.12.
- `pyproject.toml` has **empty `dependencies`** — all ML dependencies must be added.
- No `configs/` directory yet; `docs/coding-standards.md` documents the *intended*
  Hydra conventions (configs under `configs/`, `outputs/`/`multirun/` git-ignored,
  `check-yaml` pre-commit hook).

This is an initial implementation, not a revision of a stopped attempt; there is no
`Current Implementation State` section.

## Dependencies to Add

Added to `[project].dependencies` in `pyproject.toml` and locked via `uv lock` / `uv sync`:

- `torch`, `torchvision` — core tensors / pretrained encoders.
- `lightning` — Lightning training loop and loggers.
- `hydra-core` — configuration and instantiation.
- `omegaconf` — listed explicitly because the entrypoint imports `OmegaConf` directly to
  resolve/save/log the config (Hydra brings it transitively, but it is a direct import).
- `segmentation-models-pytorch` (smp) — U-Net + encoders, plus reference Dice loss.
- `albumentations` — image+mask augmentation (handles masks correctly).
- `torchmetrics` — metric base classes / building blocks.
- `wandb` — experiment tracking (used via Lightning's `WandbLogger`).
- `rich` — pretty console logging and progress bar.
- `opencv-python-headless` — listed explicitly because `transforms.py` imports `cv2`
  (`cv2.INTER_NEAREST`); although Albumentations pulls OpenCV transitively, a direct import
  warrants a direct dependency. The `-headless` variant avoids GUI/system-lib requirements.

Notes:

- Versions are resolved by `uv` and pinned in `uv.lock`. The plan does not hard-code exact
  versions, but sets sensible **lower bounds** in `[project].dependencies` for the APIs relied
  on: `albumentations` recent enough to provide `A.D4` (≥ 1.4), and a `torch` / `lightning`
  pairing with stable MPS support (recent torch 2.x). Final pins are whatever `uv` resolves
  for Python 3.12.
- `numpy` and `PyYAML` come transitively but will be listed explicitly since the code
  imports them directly.
- **Typing / Pyright strict:** `torch`, `lightning`, `torchmetrics`, and modern
  `albumentations` ship `py.typed`; `segmentation-models-pytorch` may not. To keep
  strict mode meaningful for our own code without fighting unstubbed third-party APIs,
  set `reportMissingTypeStubs = "warning"` in `[tool.pyright]` and use narrowly scoped
  `# pyright: ignore[...]` at specific call sites only where an upstream signature is
  genuinely untyped. Our own modules remain fully annotated. This trade-off is
  documented in `docs/coding-standards.md`.

## Proposed Package Layout

```
src/isic2018/
  __init__.py
  train.py                 # Hydra @hydra.main entrypoint
  logging_utils.py         # rich console + file logging setup
  data/
    __init__.py
    fake_dataset.py        # FakeISICDataset (synthetic images + masks)
    datamodule.py          # ISICDataModule (real LightningDataModule)
    transforms.py          # albumentations -> tensor adapter / helpers
  models/
    __init__.py
    lit_module.py          # LitSegmentation LightningModule
  losses/
    __init__.py
    combined.py            # BCEDiceLoss (configurable weights)
  metrics/
    __init__.py
    segmentation.py        # DiceMetric, IoUMetric, ISICScore (torchmetrics.Metric)
configs/
  config.yaml              # main config + defaults list
  data/
    fake_isic.yaml         # only data config for now; real-data seam documented in README
  model/
    unet.yaml
  loss/
    bce_dice.yaml
  optimizer/
    adamw.yaml
  scheduler/
    none.yaml              # resolves to no scheduler
    cosine.yaml            # CosineAnnealingLR, _partial_, T_max: ${trainer.max_epochs}
  trainer/
    default.yaml
    fast_dev_run.yaml
  logger/
    wandb.yaml
    none.yaml              # Trainer(logger=False): disables Lightning/W&B experiment logging
                           # only — rich/file logging via logging_utils is unaffected
  callbacks/
    default.yaml
  transforms/
    default.yaml           # train: + eval: sibling wrapper instances (aug vs. eval-only)
```

### Component design

**Fake dataset — `data/fake_dataset.py`**
`FakeISICDataset(Dataset)` deterministically (seeded) generates RGB images containing
one or more elliptical "lesion" blobs on a textured background, plus a matching binary
mask (uint8 `{0,1}`, H×W). Parameters: `length`, `image_size`, `num_classes=1`, `seed`,
optional `transform` (the callable transform wrapper described below). `__getitem__` returns
`{"image": FloatTensor[C,H,W], "mask": FloatTensor[1,H,W]}` after transforms. When
`transform is None`, the dataset applies a **minimal built-in conversion** (HWC uint8 → CHW
`float32` image in `[0,1]`, mask → `[1,H,W]` `float32` binary) so the output contract holds
without a transform; in normal use the DataModule always supplies a transform. Generation
uses NumPy + a per-index seed derived from the dataset seed so items are reproducible and
worker-safe (no shared RNG state). This mirrors the real dataset's output contract so the
DataModule and model are dataset-agnostic.

**Data module — `data/datamodule.py`**
`ISICDataModule(LightningDataModule)` is the *real* module used regardless of dataset
source. It receives, via Hydra:
- `train_dataset` / `val_dataset` / `test_dataset` as `_target_` partials (or a single
  dataset factory + split sizes) — default points at `FakeISICDataset`.
- `batch_size`, `num_workers`, `pin_memory`, `persistent_workers`, `image_size`.
- `train_transform` / `eval_transform` — the two wrapper instances from the `transforms`
  config group, wired via `${transforms.train}` / `${transforms.eval}` (train = augmented,
  eval = resize+normalize only).
`setup()` constructs datasets and injects the correct transform per split (train gets
augmentation; val/test get eval-only). **Dataset factories in config do not bind transforms
themselves** — they are `_partial_` factories, and the DataModule calls each with the
split-appropriate `transform=...` **at construction time** (not by mutating `.transform`
afterward), so the same factory is reused across splits with different transforms.
`train/val/test_dataloader()` build `DataLoader`s.
Defaults are Mac-friendly and chosen so the default `uv run isic2018-train` finishes quickly
on an M4: `batch_size: 8`, `num_workers: 4`, `pin_memory: false` (off CUDA),
`persistent_workers: true`; fake-dataset lengths `train=128`, `val=32`, `test=32`; and
`trainer.max_epochs: 5`. These are config-overridable. `persistent_workers` is forced to
`false` whenever `num_workers == 0` (PyTorch rejects the combination) — handled in the
DataModule so test/constrained overrides of `num_workers=0` are safe. With these defaults the
full default run (a few hundred 384×384 forward/backward steps on a `resnet18` U-Net) is a
short M4 run, on the order of a couple of minutes; the README documents this and how to
shrink it further (`image_size`, `trainer.max_epochs`, dataset lengths) for a near-instant
smoke run. A short docstring explains where real
ISIC image/mask paths will plug in.

**Transforms — `transforms/default.yaml` + `data/transforms.py`**
**Config shape (two sibling transforms, one wrapper class).** `configs/transforms/default.yaml`
defines **two subconfigs — `train:` and `eval:` — each a separate instance of the wrapper
class** (same `_target_`, different flags): `train` enables augmentation
(`enable_d4: true`, non-zero `rotate_limit`/`brightness_limit`/`contrast_limit`), `eval`
disables it (`enable_d4: false`, zeroed limits) so val/test get resize+normalize only. The
DataModule config wires `train_transform: ${transforms.train}` and
`eval_transform: ${transforms.eval}`, so there is no ambiguity and augmentation can never
leak into eval/test. This is verified by `tests/data/test_datamodule.py`.

**Instantiation contract (resolves the Hydra/Albumentations friction point):** each transforms
subconfig's `_target_` is the **builder/wrapper itself**, configured with **plain
parameters** (not a list of pre-instantiated `A.*` `_target_` objects). The builder receives
scalars/flags — `image_size`, `rotate_limit`, `brightness_limit`, `contrast_limit`,
`enable_d4`, `normalize_mean`, `normalize_std` — and **constructs the `A.Compose` in Python**,
which is exactly where it can pass OpenCV interpolation constants and other non-YAML-friendly
arguments. So Albumentations objects are built in code from declarative YAML parameters; YAML
never holds raw `A.*` `_target_` entries or magic interpolation integers. The pipelines:
- **Train:** `A.D4()` (the 8-element dihedral group: flips + 90° rotations, when `enable_d4`),
  `A.Affine(rotate=(-rotate_limit, rotate_limit))` (mild rotation, default ±15°),
  `A.RandomBrightnessContrast(brightness_limit, contrast_limit)` (mild, default 0.1 each),
  `A.Resize(image_size, image_size)`, `A.Normalize(...)`, `ToTensorV2`.
- **Eval:** `A.Resize`, `A.Normalize`, `ToTensorV2` only.
`image_size` is interpolated from a top-level config value so a single override changes
input resolution everywhere. **Masks must stay binary** through the pipeline: geometric
transforms (`A.Affine`, `A.Resize`) use **nearest-neighbor interpolation for the mask** so no
fractional values are introduced. To avoid magic numeric constants in YAML, the transform
**builder sets `mask_interpolation` in Python code** (passing `cv2.INTER_NEAREST`) rather than
hard-coding the integer in the config; the mask→tensor step re-binarizes defensively as a
backstop. `transforms.py` holds the tiny helper that casts
the mask to a float `[1,H,W]` tensor after `ToTensorV2` and any glue not expressible purely
in YAML. Concretely — and to avoid the fragility of running Albumentations transforms after
`ToTensorV2` — `transforms.py` exposes a small **callable wrapper class** (the transforms
config group's `_target_`) that **builds its `A.Compose` (ending in `ToTensorV2`) in
`__init__` from the plain parameters above**. Its `__call__`
runs the Compose, then performs the mask post-processing **in plain tensor code** on the
returned tensors: reshape mask `[H,W] → [1,H,W]`, cast to `float32`, binarize to
`{0.0, 1.0}`. The contract is enforced once, in one place, in code — not via additional
post-`ToTensorV2` Albumentations steps. Normalization defaults to ImageNet statistics (smp encoders are
ImageNet-pretrained).

**Model — `model/unet.yaml`**
`_target_: segmentation_models_pytorch.Unet` with `encoder_name` **defaulting to `resnet18`**
(smallest well-supported ResNet U-Net encoder — fast on M4, broadly compatible across
torch/MPS; swappable via config), `encoder_weights`
(**`null` by default** so the skeleton's default `uv run isic2018-train` is fully offline —
no implicit ImageNet download; the README documents setting `model.encoder_weights=imagenet`
for real training), `in_channels: 3`, `classes: 1`. The model outputs raw logits `[N,1,H,W]`.

**Loss — `losses/combined.py` + `loss/bce_dice.yaml`**
`BCEDiceLoss(nn.Module)` combines `nn.BCEWithLogitsLoss` and a Dice loss
(`smp.losses.DiceLoss(mode="binary", from_logits=True)`) as
`bce_weight * bce + dice_weight * dice`, with configurable weights (default 0.5/0.5) and
optional `pos_weight`. Because `nn.BCEWithLogitsLoss` requires `pos_weight` as a **tensor**,
the `BCEDiceLoss` constructor accepts a YAML scalar (or `null`) and converts it to a tensor
internally; `pos_weight: null` (no weighting) is the default. Operates on logits. Swappable via `_target_` (e.g. point the loss
group at `smp.losses.DiceLoss` directly).

**Metrics — `metrics/segmentation.py`**
Three `torchmetrics.Metric` subclasses operating on logits + binary targets. Predictions
are binarized as `sigmoid(logits) >= threshold` with a configurable **probability**
`threshold` (default 0.5) — the threshold lives in probability space, never compared
against raw logits. The three metrics:
- `DiceMetric` — **per-image** Dice averaged over all accumulated images (compute Dice for
  each image, accumulate sum + count, return sum/count). Not a global pixel-pooled Dice.
- `IoUMetric` — **per-image** IoU (Jaccard) averaged over all accumulated images, same
  per-image accumulation scheme. Consistent with `ISICScore` so tests and implementation
  agree on semantics.
- `ISICScore` — **per-image** IoU, then `mean(iou if iou >= 0.65 else 0.0)`; threshold
  0.65 configurable. `update()` accumulates per-image thresholded-IoU sums and a count so
  the result is correct across batches; standard `torchmetrics` state handles reduction
  (no distributed-specific code is added — multi-GPU is a non-goal).
A small epsilon guards empty-mask / empty-prediction division; the empty-vs-empty
convention (IoU = 1.0) is documented in the metric docstring and covered by tests.
(`torchmetrics.Metric` is the intended base for clean Lightning integration; if strict-Pyright
friction with its dynamic state proves excessive, the fallback is a plain `nn.Module`
accumulator with the same public surface — an implementation detail, not a contract change.)

**LightningModule — `models/lit_module.py`**
`LitSegmentation(LightningModule)` receives an **already-instantiated** `model` and `loss`,
plus `optimizer` and (optional) `scheduler` factories configured with **`_partial_: true`**
so `configure_optimizers()` calls `optimizer(self.parameters())` and, if present,
`scheduler(optimizer)`. `optimizer/adamw.yaml` is
`_target_: torch.optim.AdamW, _partial_: true, lr: 1e-3, weight_decay: 1e-4`.
`scheduler/cosine.yaml` is `_target_: torch.optim.lr_scheduler.CosineAnnealingLR,
_partial_: true, T_max: ${trainer.max_epochs}` (so it is fully specified when the partial is
called — no missing required args at runtime). `scheduler/none.yaml` resolves to `null`
(no scheduler); `configure_optimizers()` returns just the optimizer in that case. It owns separate metric instances for train/val/test
(cloned to avoid state leakage). `training_step` / `validation_step` / `test_step` compute
loss, update metrics, and `self.log(...)` scalars (per-step loss, per-epoch metrics) with
`prog_bar` on the key metrics. `configure_optimizers` wires optimizer + optional scheduler.
`save_hyperparameters` is used carefully: the **instantiated** `model`, `loss`, and the
optimizer/scheduler **partials are ignored** (object/partial instances don't serialize cleanly
and would bloat or break checkpoints). Lightweight scalar hparams that matter for
reproducibility (e.g. metric `threshold`, loss weights) are captured; full run reproducibility
comes from the **resolved Hydra config**, which the entrypoint saves to the run directory and
logs to W&B. This keeps checkpoints lean and loadable without importing every factory.

**Entrypoint — `train.py`**
`@hydra.main(config_path=CONFIG_PATH, config_name="config", version_base=None)`, where
`CONFIG_PATH` is a **module-level constant** in `train.py` (`"../../configs"`) so
`tests/test_config.py` can import and assert it resolves to an existing directory without
reaching into Hydra decorator internals. The
`configs/` directory lives at the **repo root** (matching the documented convention in
`docs/coding-standards.md`), and `config_path` is resolved relative to `train.py`. The
console script therefore targets **repo-checkout usage** (`uv run isic2018-train`);
packaging the YAML configs into the wheel is explicitly out of scope, and the README states
this. If the configs directory is missing at startup (e.g. the script was installed and run
outside a checkout), the entrypoint emits a **clear, actionable error** pointing at the
repo-checkout requirement rather than a raw Hydra config-path traceback. It:
1. Calls `logging_utils.setup_logging(...)` (rich stdout + file handler in the Hydra run dir).
2. `lightning.seed_everything(cfg.seed, workers=True)`.
3. `hydra.utils.instantiate` for datamodule, model, loss, lit module, logger, callbacks,
   trainer. The disabled-logger config (`logger=none`) is coerced to the explicit sentinel
   `Trainer(logger=False)` — not `None` — since Lightning treats the two differently
   (`None` falls back to the default `TensorBoardLogger`).
4. `trainer.fit(...)` then optional `trainer.test(...)`.
5. Logs the resolved config and final metrics.
Accelerator/devices default to `"auto"` so CUDA/MPS/CPU are chosen automatically; precision
defaults to `32` (MPS-safe). A console-script entry point `isic2018-train = isic2018.train:main`
is added to `pyproject.toml`.

**Logging — `logging_utils.py`**
`setup_logging(level, log_file)` installs a `rich.logging.RichHandler` for stdout and a plain
`FileHandler` writing to the Hydra run directory, on the root logger. It is **idempotent** —
it clears/replaces existing root handlers — and Hydra's own logging is disabled via the
defaults-list overrides `- override hydra/job_logging: disabled` and
`- override hydra/hydra_logging: disabled` in `config.yaml`, so console/file logs are not
duplicated by Hydra's default handlers. Lightning uses a
`RichProgressBar` callback. W&B is configured through `lightning.pytorch.loggers.WandbLogger`
with `mode` (`online`/`offline`/`disabled`) configurable. The **default is `offline`** so the
end-to-end synthetic-data pipeline runs without a W&B login or network (artifacts are written
locally and can be synced later); the README documents `logger.mode=online` to enable cloud
tracking and `logger=none` to disable **experiment/W&B** logging (console + file logging via
`logging_utils` always stays on). Tests use `logger=none`.
The logger's `save_dir` is set to the **Hydra run directory**
(`${hydra:runtime.output_dir}`) so W&B's local `wandb/` files land under the git-ignored
`outputs/`/`multirun/` tree rather than the repo root; as a belt-and-suspenders measure,
`wandb/` is also added to `.gitignore`.

### Configuration shape

`config.yaml` defaults list (`_self_` **last** so top-level values defined here — e.g.
`image_size` — win over group defaults, the conventional Hydra ordering):

```yaml
defaults:
  - data: fake_isic
  - transforms: default
  - model: unet
  - loss: bce_dice
  - optimizer: adamw
  - scheduler: none
  - logger: wandb        # group default file sets mode: offline
  - callbacks: default
  - trainer: default
  - _self_

seed: 42
image_size: 384
task_name: isic2018-seg
run_test: true
```

`image_size` is referenced by `transforms` and `data` via interpolation
(`${image_size}`), so one override (`image_size=256`) changes resolution everywhere.
(Interpolations resolve at access time, independent of defaults-list order.) Group configs
**must not redefine their own `image_size`** — they only interpolate the single top-level
value, so overriding `image_size` has one unambiguous effect.

## Affected Files and Components

**New source files:** `src/isic2018/train.py`, `logging_utils.py`,
`data/{__init__,fake_dataset,datamodule,transforms}.py`,
`models/{__init__,lit_module}.py`, `losses/{__init__,combined}.py`,
`metrics/{__init__,segmentation}.py`.

**New config files:** the full `configs/` tree listed above.

**Modified:**
- `pyproject.toml` — runtime dependencies, `[project.scripts]` entry point, Pyright
  `reportMissingTypeStubs` setting, and a registered `slow` marker under
  `[tool.pytest.ini_options].markers`; `uv.lock` regenerated.
- `README.md` — training quickstart (how to run, choose device, configure W&B, override
  `image_size`/`batch_size`).
- `docs/coding-standards.md` — note the Pyright stub trade-off and that `configs/` now
  exists with the documented conventions.
- `.gitignore` — add `wandb/` (offline W&B local artifacts at the repo root, as a backstop to
  the logger `save_dir` pointing into the already-ignored `outputs/` tree).

**New tests:** under `tests/` (see below).

## Testing

All tests run on **CPU** with the **fake dataset**, **W&B disabled**, and
**`encoder_weights=null`** (no network, no downloads), kept fast.

- `tests/data/test_fake_dataset.py` — output keys, shapes `[3,H,W]`/`[1,H,W]`, dtypes,
  mask values in `{0,1}`, determinism for a fixed seed, worker-safe variation across indices.
- `tests/data/test_datamodule.py` — `setup()` + dataloaders yield correctly-shaped batches;
  transform wiring is asserted **deterministically** by inspecting the constructed
  transform/config attached to each split (train pipeline contains the augmentation
  transforms, eval pipeline does not), not by comparing random augmentation outputs. A focused
  case resizes a binary mask through the transform wrapper and asserts the output stays binary
  (`{0,1}` only), catching accidental bilinear mask interpolation.
- `tests/metrics/test_metrics.py` — Dice/IoU against hand-computed cases; **ISICScore**
  exactly reproduces `mean(iou if iou>=0.65 else 0)` on crafted predictions (including the
  0.65 boundary and empty-mask convention).
- `tests/losses/test_loss.py` — `BCEDiceLoss` returns a finite scalar; weight extremes
  reduce to pure BCE / pure Dice; perfect prediction approaches the loss minimum.
- `tests/models/test_lit_module.py` — forward pass shape `[N,1,H,W]`; one
  `training_step`/`validation_step` runs and produces a finite loss.
- `tests/test_config.py` — Hydra composes the default config and `instantiate` builds
  datamodule/model/loss/lit module without error (small overrides for speed). Includes a case
  composing swappable overrides together (`logger=none scheduler=cosine image_size=64`) to
  guard the "swappable components" goal against Hydra interpolation/edge-case breakage, and
  asserts the entrypoint's resolved `config_path` points at an existing `configs/` directory
  (covering the known repo-checkout config-discovery sharp edge in-process).
- `tests/test_train_smoke.py` — end-to-end `Trainer(fast_dev_run=True)` (or
  `limit_*_batches=1`, `max_epochs=1`) on fake data, CPU, logger disabled, asserting the
  run completes and logs metrics. `trainer/fast_dev_run.yaml` contains **only `Trainer` keys**
  (e.g. `fast_dev_run: true`) so it never passes invalid args to `lightning.Trainer`; the
  non-Trainer shrink knobs (`image_size=64`, `data.batch_size`, fake-dataset lengths) are
  supplied as **separate compose/CLI overrides** by the test, not embedded under the `trainer`
  group — so no expensive 384×384 SMP forward/backward runs in CI.
- `tests/test_cli.py` — invokes the console script end-to-end via `subprocess`
  (`uv run isic2018-train trainer=fast_dev_run logger=none model.encoder_weights=null
  image_size=64 data.batch_size=2` — i.e. the **same shrink overrides** as the smoke test so
  even if it runs it is fast) and
  asserts a zero exit code, **running with the repo root as the working directory** to match
  the stated repo-checkout-only support boundary. This exercises the **repo-checkout** `console_script` +
  `config_path` resolution that in-process Hydra composition does not (it does not assert any
  installed-wheel behavior). It is decorated with a registered `@pytest.mark.slow` marker
  (declared in `[tool.pytest.ini_options].markers`) and skipped when the `isic2018-train`
  command (`uv run isic2018-train`) cannot run — i.e. `uv` is not on `PATH` or the test is
  not running from a repo checkout — so constrained CI can deselect it with `-m "not slow"`
  without failing collection. Core acceptance does **not** depend on this test: the in-process
  `test_config` and `test_train_smoke` already validate config composition and end-to-end
  training, so `pytest -m "not slow"` remains a complete correctness gate; the CLI test is
  additive coverage of the packaging/console-script seam.

After implementation, the standard checks must pass: `uv run ruff check .`,
`uv run ruff format --check .`, `uv run pyright` (strict), and `uv run pytest`. Because the plan changes
`[tool.pyright]` (`reportMissingTypeStubs`), confirming a clean `pyright` run is part of the
acceptance criteria, not just the runtime tests.

Existing `tests/test_smoke.py` is retained. Tests are organized in subpackages mirroring
`src/`. The highest-risk contracts — and thus the priority order if implementation time is
constrained — are `test_metrics` (ISIC-score correctness), `test_config` (Hydra composition /
instantiation), and `test_train_smoke` (end-to-end run); these three are the core proof that
"the code works in principle," with the remaining tests filling out coverage.

## Documentation

- **README.md:** add a "Training" section — `uv run isic2018-train` (offline by default,
  repo-checkout only), selecting the device (auto), overriding
  `image_size`/`batch_size`/`trainer.max_epochs`, enabling W&B (`logger.mode=online`) or
  disabling logging (`logger=none`), opting into pretrained weights
  (`model.encoder_weights=imagenet`), **where offline W&B artifacts land** (under the per-run
  `outputs/**/wandb/` via the logger `save_dir`; a repo-root `wandb/` is git-ignored only as a
  fallback), and the **real-data seam**: how to add a real
  `ISICDataset` and a `data/isic2018.yaml` config (the dataset `_target_` and transform
  config are the only touch points) when real data is introduced later.
- **docs/coding-standards.md:** record the Pyright `reportMissingTypeStubs` decision and
  confirm `configs/` now follows the documented Hydra conventions.
- Module/class docstrings explain the dataset output contract and where real ISIC data
  will plug in, so the synthetic→real transition is obvious.
- No duplicate documents are created; existing docs are updated in place.

## Risks and Assumptions

- **MPS coverage:** some ops may fall back to CPU or be unsupported in older torch; default
  precision `32` and `accelerator="auto"` mitigate this. If an smp op is unsupported on MPS,
  a CPU fallback note is added to the README. Automated tests run on **CPU only** (CI has no
  accelerator); MPS/CUDA auto-selection is validated by **manual verification** — the README
  includes a checklist step (run `uv run isic2018-train` and confirm the logged
  `accelerator`/device resolves to `mps`/`cuda` when available, or override
  `trainer.accelerator=cpu` to force CPU). The CPU smoke test remains the authoritative
  "it works" signal.
- **Pyright strict vs. untyped libs:** mitigated by `reportMissingTypeStubs = "warning"`
  plus targeted ignores; our own code stays fully typed. Accepted trade-off.
- **Hydra `_target_` for albumentations:** rather than verbose raw `A.*` `_target_` trees in
  YAML, the transforms group uses a **Python wrapper builder** whose `_target_` takes plain
  scalar parameters and constructs the `A.Compose` in code (where interpolation constants and
  mask→tensor glue live). Implementation must **not** reintroduce raw Albumentations
  `_target_` config trees.
- **Network in tests:** avoided by `encoder_weights=null` and W&B disabled; ImageNet weights
  are only fetched for real runs.
- **`config_path` resolution (repo-checkout only):** `configs/` is **not** packaged into the
  wheel, so the console script is supported **only when run from a repo checkout** (e.g.
  `uv run isic2018-train`). This is the single, explicit guarantee — there is no claim of
  installed-wheel config discovery. The config-composition test and the `tests/test_cli.py`
  subprocess test both exercise this repo-checkout mode; if wheel-distributed configs are
  needed later, configs would move under `src/isic2018/configs` with hatch package-data — out
  of scope here.
- **Dependency footprint / first `uv sync`:** torch + smp + wandb is large; this is inherent
  to the requirements. CI/time impact is noted but unavoidable.
- **W&B process cleanup:** the entrypoint relies on Lightning's `WandbLogger` teardown as the
  single source of run finalization — no manual `wandb.finish()` in the happy path. A guarded
  `finally`-based finish is added **only if** implementation surfaces a real un-finalized-run
  leak; it is not built preemptively. Tests sidestep the question entirely with `logger=none`,
  which resolves to `Trainer(logger=False)` and means **no `WandbLogger` is constructed and
  W&B is never imported/initialized** during tests — keeping smoke tests deterministic and
  lightweight.

## Out of Scope

Real ISIC 2018 data download/ingestion, training-to-convergence, multi-GPU/distributed,
ONNX/inference, and automated W&B-backed sweeps. The structure leaves clear seams
(`data/isic2018.yaml`, dataset `_target_`, transform config) for these follow-ups.
