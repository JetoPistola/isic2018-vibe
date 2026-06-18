"""Hydra entrypoint for K-fold cross-validation training on real ISIC 2018 data.

Trains ``num_folds`` models, one per fold of the training split (the official ISIC
validation/test splits are never used). Per-epoch loss/metrics stream to Weights & Biases
during ``fit`` (online by default); each fold's W&B run summary is set from its best
checkpoint; and a final per-fold + overall-mean summary is written to ``cv_summary.yaml``,
logged to the console, and — when W&B is enabled — recorded in a grouped ``cv-summary`` run.

The run is restartable: re-running into the same output directory (e.g.
``isic2018-crossval hydra.run.dir=<previous run dir>``, launched from the same working
directory) skips folds that already completed, resumes a fold interrupted mid-training from
its last checkpoint, and continues each fold's existing W&B run. The configuration is pinned
to the original run via a ``crossval_config.yaml`` snapshot, so restart-time overrides (other
than ``hydra.run.dir``) are ignored.

Like ``train.py``, the ``configs/`` directory lives at the repo root, so the
``isic2018-crossval`` console script is supported only from a repository checkout.
"""

from __future__ import annotations

import logging
import statistics
from pathlib import Path
from typing import Any

import hydra
import lightning.pytorch as pl
import yaml
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError

from isic2018 import ensemble_test
from isic2018.callbacks import BestMetricsTracker, WandbValImageLogger
from isic2018.device import apply_matmul_precision, register_device_resolver
from isic2018.logging_utils import setup_logging

# The device-profile resolver must be registered before Hydra composes the config (the defaults
# list references ${detect_device:}); registering at import is early enough for @hydra.main.
register_device_resolver()

CONFIG_PATH = "../../configs"
CONFIG_DIR = (Path(__file__).parent / CONFIG_PATH).resolve()

# The cross-validation selection criterion, shared by ModelCheckpoint and BestMetricsTracker
# so the captured best metrics match the checkpoint Lightning selects.
MONITOR = "val/isic_score"
MONITOR_MODE = "max"

log = logging.getLogger(__name__)


def _cv_group_id(cfg: DictConfig, output_dir: Path) -> str:
    """Deterministic W&B group id shared by all fold runs and the summary run.

    Derived from ``task_name`` and the output directory name, so it is stable both under an
    active Hydra run and when ``run_cv`` is driven in-process (no ``HydraConfig``).
    """
    return f"{cfg.get('task_name', 'isic2018-cv')}-cv-{output_dir.name}"


def _build_fold_logger(
    cfg: DictConfig,
    output_dir: Path,
    group: str,
    name: str,
    *,
    run_id: str | None = None,
    resume: str | None = None,
) -> Any:
    """Build a per-run W&B logger, or ``False`` when experiment logging is disabled.

    ``save_dir`` is passed explicitly so the logger never depends on the config's
    ``${hydra:runtime.output_dir}`` interpolation (which only resolves under an active Hydra
    run). ``logger=none`` (``cfg.logger is None``) disables W&B entirely.

    When resuming a fold, ``run_id``/``resume`` are forwarded to W&B (as ``id``/``resume``) so
    the fold's existing run continues instead of a duplicate being created. They are supplied
    only for resumed/non-completed folds and omitted on a fresh fold.
    """
    if cfg.get("logger") is None:
        return False
    extra: dict[str, Any] = {}
    if run_id is not None:
        extra["id"] = run_id
    if resume is not None:
        extra["resume"] = resume
    return instantiate(cfg.logger, name=name, group=group, save_dir=str(output_dir), **extra)


def _build_fold_callbacks(
    fold_dir: Path, tracker: BestMetricsTracker, *, logging_enabled: bool, num_val_images: int = 5
) -> list[pl.Callback]:
    """Callbacks for a single fold, built independently so checkpoint paths never collide.

    ``tracker`` is ordered before ``ModelCheckpoint`` so it updates its best-so-far state in
    ``on_validation_end`` before the checkpoint is written; the checkpoint then captures the
    tracker's current-epoch state, which is what makes a mid-fold resume report the correct
    pre-interruption best.
    """
    callbacks: list[pl.Callback] = [
        tracker,
        ModelCheckpoint(
            dirpath=str(fold_dir / "checkpoints"),
            monitor=MONITOR,
            mode=MONITOR_MODE,
            save_top_k=1,
            save_last=True,
            filename="epoch{epoch:02d}-isic{val/isic_score:.3f}",
            auto_insert_metric_name=False,
        ),
    ]
    if logging_enabled:
        # LearningRateMonitor and the W&B image logger both require a logger; only add them
        # when one is present. A fresh image logger per fold keeps its cached selection
        # scoped to the fold's validation set.
        callbacks.append(LearningRateMonitor(logging_interval="epoch"))
        callbacks.append(WandbValImageLogger(num_images=num_val_images))
    return callbacks


def _finish_logger(logger: Any) -> None:
    """Finalize a W&B run so the next run starts clean and local data is flushed."""
    logger.experiment.finish()


def _resolved_config_container(cfg: DictConfig) -> Any:
    """Return ``cfg`` as a plain container for W&B, resolving interpolations best-effort.

    Normally resolves all interpolations (so W&B records concrete values). If resolution fails —
    e.g. ``${hydra:runtime.output_dir}`` when ``run_cv`` is driven in-process without an active Hydra
    job — falls back to the unresolved container instead of aborting the run. Recording the config is
    a convenience, not a training dependency, so it must never crash the run; the failure is logged at
    WARNING so an *unexpected* resolution error stays visible rather than being silently swallowed.
    """
    try:
        return OmegaConf.to_container(cfg, resolve=True)
    except InterpolationResolutionError as exc:
        log.warning("Could not fully resolve config for W&B; logging unresolved values instead: %s", exc)
        return OmegaConf.to_container(cfg, resolve=False)


def _summarize(fold_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-fold best metrics into per-fold entries plus overall mean/std."""
    metric_keys = sorted(fold_results[0]["metrics"].keys())
    overall: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        values = [result["metrics"][key] for result in fold_results]
        overall[key] = {
            "mean": statistics.fmean(values),
            "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        }
    return {
        "num_folds": len(fold_results),
        "folds": [
            {"fold": result["fold"], "best_epoch": result["best_epoch"], "metrics": result["metrics"]}
            for result in fold_results
        ],
        "overall": overall,
    }


def _render_summary_table(summary: dict[str, Any]) -> str:
    """Render the summary as an aligned text table: one row per fold plus mean/std rows."""
    metric_keys = sorted(summary["overall"].keys())
    header = ["fold", "epoch", *metric_keys]
    rows = [
        [str(fold["fold"]), str(fold["best_epoch"]), *(f"{fold['metrics'][key]:.4f}" for key in metric_keys)]
        for fold in summary["folds"]
    ]
    mean_row = ["mean", "", *(f"{summary['overall'][key]['mean']:.4f}" for key in metric_keys)]
    std_row = ["std", "", *(f"{summary['overall'][key]['std']:.4f}" for key in metric_keys)]

    # header/rows/mean_row/std_row are all built from the same metric_keys, so they are equal length.
    widths = [max(len(cell) for cell in column) for column in zip(header, *rows, mean_row, std_row, strict=True)]

    def render(cells: list[str]) -> str:
        return "  ".join(cell.rjust(widths[i]) for i, cell in enumerate(cells))

    separator = "  ".join("-" * width for width in widths)
    lines = [render(header), separator, *(render(row) for row in rows), separator, render(mean_row), render(std_row)]
    return "\n".join(lines)


def _write_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    (output_dir / "cv_summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    table = _render_summary_table(summary)
    ensemble = summary.get("test_ensemble")
    if ensemble:
        ensemble_lines = "\n".join(f"  {key}: {value:.4f}" for key, value in sorted(ensemble.items()))
        table = f"{table}\n\nEnsemble test (original resolution):\n{ensemble_lines}"
    log.info("Cross-validation summary:\n%s", table)


def _log_summary_to_wandb(
    cfg: DictConfig, output_dir: Path, group: str, fold_results: list[dict[str, Any]], summary: dict[str, Any]
) -> None:
    """Record the per-fold table and overall mean/std in a grouped ``cv-summary`` W&B run."""
    if cfg.get("logger") is None:
        return
    import wandb

    logger = _build_fold_logger(cfg, output_dir, group, "cv-summary")
    experiment = logger.experiment

    metric_keys = sorted(fold_results[0]["metrics"].keys())
    table = wandb.Table(columns=["fold", "best_epoch", *metric_keys])
    for result in fold_results:
        # wandb.Table.add_data is untyped in the wandb stubs.
        table.add_data(  # pyright: ignore[reportUnknownMemberType]
            result["fold"], result["best_epoch"], *(result["metrics"][key] for key in metric_keys)
        )
    experiment.log({"cv/per_fold": table})

    for key, stats in summary["overall"].items():
        experiment.summary[f"overall/{key}/mean"] = stats["mean"]
        experiment.summary[f"overall/{key}/std"] = stats["std"]
    ensemble = summary.get("test_ensemble")
    if ensemble:
        for key, value in ensemble.items():
            experiment.summary[f"test_ensemble/{key.removeprefix('test/')}"] = value
    _finish_logger(logger)


def _maybe_run_ensemble_test(cfg: DictConfig, output_dir: Path) -> dict[str, float] | None:
    """Run the logit-averaging ensemble test, or return ``None`` on a guarded skip.

    The ensemble test is optional reporting and must never abort an otherwise-successful
    cross-validation run, so this wrapper converts the narrow, expected "no test step possible"
    conditions — :class:`~isic2018.ensemble_test.TestDataUnavailableError` (test data
    unconfigured/unresolvable/missing) and :class:`~isic2018.ensemble_test.EnsembleCheckpointError`
    (checkpoint layout) — into a warning + ``None``. Every other failure (a real bug or environment
    problem) propagates and fails the run, per the failure policy. The result is always recomputed
    against the current checkpoints (no cache read-back) so it can never be stale; on success the
    metrics are persisted to ``ensemble_test.yaml`` as an artifact.
    """
    if not cfg.get("run_ensemble_test", True):
        log.info("Ensemble test disabled (run_ensemble_test=false); skipping.")
        return None
    device = ensemble_test.select_inference_device(cfg)
    try:
        metrics = ensemble_test.evaluate_ensemble(
            cfg, output_dir, device, save_masks_dir=cfg.get("save_predicted_masks_dir")
        )
    except (ensemble_test.TestDataUnavailableError, ensemble_test.EnsembleCheckpointError) as exc:
        log.warning("Skipping ensemble test: %s", exc)
        return None
    (output_dir / ensemble_test.ENSEMBLE_RESULT_NAME).write_text(yaml.safe_dump(metrics, sort_keys=False))
    log.info("Ensemble test metrics (original resolution): %s", metrics)
    return metrics


# Restart artifacts written under the run's output directory.
CONFIG_SNAPSHOT_NAME = "crossval_config.yaml"
FOLD_RESULT_NAME = "fold_result.yaml"
WANDB_RUN_ID_NAME = "wandb_run_id.txt"


def _pin_config(cfg: DictConfig, output_dir: Path) -> tuple[DictConfig, bool]:
    """Return ``(config_to_run, resumed)``, pinning the configuration across restarts.

    On the first run, save ``cfg`` (unresolved, so runtime-dependent interpolations like
    ``${hydra:runtime.output_dir}`` survive) to ``output_dir/crossval_config.yaml`` and return
    it with ``resumed=False``. On a restart (the snapshot already exists), load and return the
    snapshot instead with ``resumed=True``, so the continued run uses the original configuration
    regardless of restart-time overrides.

    Must be called before any other runtime decision (logging, ``num_folds``, loggers) so
    nothing keys off the incoming overrides before the pinned config takes over. The caller logs
    the resume (logging is not configured yet at this point).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = output_dir / CONFIG_SNAPSHOT_NAME
    if snapshot_path.exists():
        pinned = OmegaConf.load(snapshot_path)
        assert isinstance(pinned, DictConfig)
        return pinned, True
    OmegaConf.save(cfg, snapshot_path)
    return cfg, False


def run_cv(cfg: DictConfig, output_dir: Path | None = None) -> dict[str, Any]:
    """Run K-fold cross-validation; return the per-fold + overall metrics summary.

    ``output_dir`` defaults to the Hydra run directory; it is exposed so the pipeline can be
    driven in-process (e.g. by tests) without an active Hydra run.
    """
    if output_dir is None:
        output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir = Path(output_dir)

    # Pin the configuration before any other runtime decision: on a restart this replaces the
    # incoming (possibly re-overridden) config with the original run's snapshot.
    cfg, resumed = _pin_config(cfg, output_dir)

    setup_logging(level=cfg.get("log_level", "INFO"), log_file=output_dir / "cross_validate.log")
    if resumed:
        log.info("Resuming cross-validation with pinned config from %s", output_dir / CONFIG_SNAPSHOT_NAME)

    # Apply the (pinned) device profile's matmul precision before any fold trains. Placed after
    # _pin_config so a restart uses the original profile's setting, not a restart-time override.
    apply_matmul_precision(cfg)

    num_folds = int(cfg.num_folds)
    if num_folds < 2:
        raise ValueError(f"num_folds must be >= 2 for cross-validation, got {num_folds}")
    group = _cv_group_id(cfg, output_dir)
    log.info("Starting %d-fold cross-validation (group=%s)", num_folds, group)

    fold_results: list[dict[str, Any]] = []
    for fold in range(num_folds):
        fold_dir = output_dir / f"fold_{fold}"
        result_path = fold_dir / FOLD_RESULT_NAME

        # Completed fold: load its persisted result and skip; its W&B run is never recreated.
        if result_path.exists():
            result = yaml.safe_load(result_path.read_text())
            log.info("Fold %d already complete; loaded cached result (epoch %s)", fold, result["best_epoch"])
            fold_results.append(result)
            continue

        fold_dir.mkdir(parents=True, exist_ok=True)
        # The split seed is fixed (in cfg.data); the training seed varies per fold.
        pl.seed_everything(cfg.seed + fold, workers=True)

        datamodule = instantiate(cfg.data, fold=fold, num_folds=num_folds)
        model = instantiate(cfg.model)
        loss = instantiate(cfg.loss)
        optimizer = instantiate(cfg.optimizer)
        scheduler = instantiate(cfg.scheduler) if cfg.get("scheduler") is not None else None
        lit_module = instantiate(cfg.module, model=model, loss=loss, optimizer=optimizer, scheduler=scheduler)

        # Continue this fold's existing W&B run if one was already started for it (keyed off the
        # saved run id, independent of training state), so a resume never duplicates the run.
        wandb_id_path = fold_dir / WANDB_RUN_ID_NAME
        saved_run_id = wandb_id_path.read_text().strip() if wandb_id_path.exists() else None
        logger = _build_fold_logger(
            cfg,
            output_dir,
            group,
            f"fold{fold}",
            run_id=saved_run_id,
            resume="allow" if saved_run_id is not None else None,
        )
        logging_enabled = logger is not False
        if logging_enabled and saved_run_id is None:
            # Persist the actual W&B run id before fit, so even an interruption before the first
            # checkpoint leaves a recoverable id to resume rather than starting a duplicate run.
            wandb_id_path.write_text(f"{logger.experiment.id}\n")
        if logging_enabled:
            # Record the full resolved (pinned) config on the run; Lightning otherwise logs only
            # the module's saved hyperparameters (just `threshold`). allow_val_change lets a resumed
            # run re-set the identical values without raising.
            logger.experiment.config.update(_resolved_config_container(cfg), allow_val_change=True)

        tracker = BestMetricsTracker(monitor=MONITOR, mode=MONITOR_MODE)
        callbacks = _build_fold_callbacks(
            fold_dir, tracker, logging_enabled=logging_enabled, num_val_images=int(cfg.get("num_val_images", 5))
        )

        # default_root_dir is overridden explicitly so the config's ${hydra:runtime.output_dir}
        # interpolation is never resolved (it only resolves under an active Hydra run).
        trainer: pl.Trainer = instantiate(
            cfg.trainer, logger=logger, callbacks=callbacks, default_root_dir=str(fold_dir)
        )

        # Resume mid-fold from the last checkpoint when one exists; Lightning restores epoch,
        # optimizer/scheduler, RNG, and the tracker's best-so-far state from it.
        last_ckpt = fold_dir / "checkpoints" / "last.ckpt"
        ckpt_path = str(last_ckpt) if last_ckpt.exists() else None
        if ckpt_path is not None:
            log.info("Resuming fold %d from %s", fold, ckpt_path)
        trainer.fit(lit_module, datamodule=datamodule, ckpt_path=ckpt_path)

        if tracker.best_metrics is None or tracker.best_epoch is None:
            raise RuntimeError(
                f"Fold {fold}: monitored metric '{MONITOR}' was never logged; cannot determine "
                "the best-checkpoint metrics."
            )

        result = {"fold": fold, "best_epoch": tracker.best_epoch, "metrics": tracker.best_metrics}
        # Write the authoritative completion marker before the optional W&B summary block, so it
        # never depends on W&B cleanup succeeding after training has already finished.
        result_path.write_text(yaml.safe_dump(result, sort_keys=False))

        if logging_enabled:
            for key, value in tracker.best_metrics.items():
                logger.experiment.summary[f"best/{key}"] = value
            logger.experiment.summary["best/epoch"] = tracker.best_epoch
            _finish_logger(logger)

        log.info("Fold %d best metrics (epoch %d): %s", fold, tracker.best_epoch, tracker.best_metrics)
        fold_results.append(result)

    summary = _summarize(fold_results)
    # Write the validation-only summary first so cv_summary.yaml is durably persisted regardless of
    # the (optionally fatal) ensemble step; rewrite it with the ensemble metrics on success.
    _write_summary(output_dir, summary)
    ensemble_metrics = _maybe_run_ensemble_test(cfg, output_dir)
    if ensemble_metrics is not None:
        summary["test_ensemble"] = ensemble_metrics
        _write_summary(output_dir, summary)
    _log_summary_to_wandb(cfg, output_dir, group, fold_results, summary)
    return summary


@hydra.main(config_path=str(CONFIG_DIR), config_name="crossval", version_base=None)
def _hydra_main(cfg: DictConfig) -> None:
    run_cv(cfg)


def main() -> None:
    """Console-script entrypoint with a friendly check for the configs directory."""
    if not CONFIG_DIR.is_dir():
        raise SystemExit(
            f"Config directory not found at {CONFIG_DIR}.\n"
            "isic2018-crossval must be run from a repository checkout (the Hydra configs are "
            "not packaged into the installed wheel)."
        )
    _hydra_main()


if __name__ == "__main__":
    main()
