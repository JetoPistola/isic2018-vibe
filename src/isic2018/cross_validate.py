"""Hydra entrypoint for K-fold cross-validation training on real ISIC 2018 data.

Trains ``num_folds`` models, one per fold of the training split (the official ISIC
validation/test splits are never used). Per-epoch loss/metrics stream to Weights & Biases
during ``fit`` (online by default); each fold's W&B run summary is set from its best
checkpoint; and a final per-fold + overall-mean summary is written to ``cv_summary.yaml``,
logged to the console, and — when W&B is enabled — recorded in a grouped ``cv-summary`` run.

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
from omegaconf import DictConfig

from isic2018.callbacks import BestMetricsTracker, WandbValImageLogger
from isic2018.logging_utils import setup_logging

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


def _build_fold_logger(cfg: DictConfig, output_dir: Path, group: str, name: str) -> Any:
    """Build a fresh per-run W&B logger, or ``False`` when experiment logging is disabled.

    ``save_dir`` is passed explicitly so the logger never depends on the config's
    ``${hydra:runtime.output_dir}`` interpolation (which only resolves under an active Hydra
    run). ``logger=none`` (``cfg.logger is None``) disables W&B entirely.
    """
    if cfg.get("logger") is None:
        return False
    return instantiate(cfg.logger, name=name, group=group, save_dir=str(output_dir))


def _build_fold_callbacks(
    fold_dir: Path, tracker: BestMetricsTracker, *, logging_enabled: bool, num_val_images: int = 5
) -> list[pl.Callback]:
    """Callbacks for a single fold, built independently so checkpoint paths never collide."""
    callbacks: list[pl.Callback] = [
        ModelCheckpoint(
            dirpath=str(fold_dir / "checkpoints"),
            monitor=MONITOR,
            mode=MONITOR_MODE,
            save_top_k=1,
            save_last=True,
            filename="epoch{epoch:02d}-isic{val/isic_score:.3f}",
            auto_insert_metric_name=False,
        ),
        tracker,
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


def _write_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    rendered = yaml.safe_dump(summary, sort_keys=False)
    (output_dir / "cv_summary.yaml").write_text(rendered)
    log.info("Cross-validation summary:\n%s", rendered)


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
    _finish_logger(logger)


def run_cv(cfg: DictConfig, output_dir: Path | None = None) -> dict[str, Any]:
    """Run K-fold cross-validation; return the per-fold + overall metrics summary.

    ``output_dir`` defaults to the Hydra run directory; it is exposed so the pipeline can be
    driven in-process (e.g. by tests) without an active Hydra run.
    """
    if output_dir is None:
        output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir = Path(output_dir)
    setup_logging(level=cfg.get("log_level", "INFO"), log_file=output_dir / "cross_validate.log")

    num_folds = int(cfg.num_folds)
    if num_folds < 2:
        raise ValueError(f"num_folds must be >= 2 for cross-validation, got {num_folds}")
    group = _cv_group_id(cfg, output_dir)
    log.info("Starting %d-fold cross-validation (group=%s)", num_folds, group)

    fold_results: list[dict[str, Any]] = []
    for fold in range(num_folds):
        # The split seed is fixed (in cfg.data); the training seed varies per fold.
        pl.seed_everything(cfg.seed + fold, workers=True)
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        datamodule = instantiate(cfg.data, fold=fold, num_folds=num_folds)
        model = instantiate(cfg.model)
        loss = instantiate(cfg.loss)
        optimizer = instantiate(cfg.optimizer)
        scheduler = instantiate(cfg.scheduler) if cfg.get("scheduler") is not None else None
        lit_module = instantiate(cfg.module, model=model, loss=loss, optimizer=optimizer, scheduler=scheduler)

        logger = _build_fold_logger(cfg, output_dir, group, f"fold{fold}")
        logging_enabled = logger is not False
        tracker = BestMetricsTracker(monitor=MONITOR, mode=MONITOR_MODE)
        callbacks = _build_fold_callbacks(
            fold_dir, tracker, logging_enabled=logging_enabled, num_val_images=int(cfg.get("num_val_images", 5))
        )

        # default_root_dir is overridden explicitly so the config's ${hydra:runtime.output_dir}
        # interpolation is never resolved (it only resolves under an active Hydra run).
        trainer: pl.Trainer = instantiate(
            cfg.trainer, logger=logger, callbacks=callbacks, default_root_dir=str(fold_dir)
        )
        trainer.fit(lit_module, datamodule=datamodule)

        if tracker.best_metrics is None or tracker.best_epoch is None:
            raise RuntimeError(
                f"Fold {fold}: monitored metric '{MONITOR}' was never logged; cannot determine "
                "the best-checkpoint metrics."
            )

        if logging_enabled:
            for key, value in tracker.best_metrics.items():
                logger.experiment.summary[f"best/{key}"] = value
            logger.experiment.summary["best/epoch"] = tracker.best_epoch
            _finish_logger(logger)

        log.info("Fold %d best metrics (epoch %d): %s", fold, tracker.best_epoch, tracker.best_metrics)
        fold_results.append({"fold": fold, "best_epoch": tracker.best_epoch, "metrics": tracker.best_metrics})

    summary = _summarize(fold_results)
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
