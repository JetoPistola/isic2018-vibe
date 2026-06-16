"""Hydra entrypoint for training the segmentation model.

The ``configs/`` directory lives at the repository root, so the ``isic2018-train`` console
script is supported only when run from a repo checkout (the YAML configs are not packaged
into the wheel). ``main`` fails fast with an actionable message if the configs are missing.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import hydra
import lightning.pytorch as pl
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch.callbacks import LearningRateMonitor
from omegaconf import DictConfig, OmegaConf

from isic2018.device import apply_matmul_precision, register_device_resolver
from isic2018.logging_utils import setup_logging

# The device-profile resolver must be registered before Hydra composes the config (the defaults
# list references ${detect_device:}); registering at import is early enough for @hydra.main.
register_device_resolver()

# Resolved to an absolute path relative to this file so it works from any working directory
# in a repo checkout. An absolute config_path is required for the installed console script:
# Hydra otherwise resolves a relative config_path against the package (importlib), which
# cannot see the repo-root configs/ directory.
CONFIG_PATH = "../../configs"
CONFIG_DIR = (Path(__file__).parent / CONFIG_PATH).resolve()

log = logging.getLogger(__name__)


def _build_logger(cfg: DictConfig) -> Any:
    """Instantiate the experiment logger, or ``False`` to disable it.

    Lightning treats ``logger=None`` as "use the default logger", so the disabled case is
    coerced to the explicit ``False`` sentinel.
    """
    if cfg.get("logger") is None:
        return False
    return instantiate(cfg.logger)


def _build_callbacks(cfg: DictConfig) -> list[pl.Callback]:
    callbacks_cfg = cfg.get("callbacks")
    if callbacks_cfg is None:
        return []
    return [instantiate(cb) for cb in callbacks_cfg.values()]


def run(cfg: DictConfig, output_dir: Path | None = None) -> dict[str, float]:
    """Run training (and optional testing) for a resolved config; return final metrics.

    ``output_dir`` defaults to the Hydra run directory; it is exposed so the pipeline can be
    driven in-process (e.g. by tests) without an active Hydra run.
    """
    if output_dir is None:
        output_dir = Path(HydraConfig.get().runtime.output_dir)
    setup_logging(level=cfg.get("log_level", "INFO"), log_file=output_dir / "train.log")

    log.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg, resolve=True))
    (output_dir / "config_resolved.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))

    pl.seed_everything(cfg.seed, workers=True)
    apply_matmul_precision(cfg)

    datamodule = instantiate(cfg.data)
    model = instantiate(cfg.model)
    loss = instantiate(cfg.loss)
    optimizer = instantiate(cfg.optimizer)
    scheduler = instantiate(cfg.scheduler) if cfg.get("scheduler") is not None else None

    lit_module = instantiate(
        cfg.module,
        model=model,
        loss=loss,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    logger = _build_logger(cfg)
    callbacks = _build_callbacks(cfg)
    if logger is False:
        # LearningRateMonitor requires a logger; drop it when experiment logging is disabled.
        callbacks = [cb for cb in callbacks if not isinstance(cb, LearningRateMonitor)]

    trainer: pl.Trainer = instantiate(cfg.trainer, logger=logger, callbacks=callbacks)

    trainer.fit(lit_module, datamodule=datamodule)
    if cfg.get("run_test", False):
        trainer.test(lit_module, datamodule=datamodule)

    metrics = {k: float(v) for k, v in trainer.callback_metrics.items()}
    log.info("Final metrics: %s", metrics)
    return metrics


@hydra.main(config_path=str(CONFIG_DIR), config_name="config", version_base=None)
def _hydra_main(cfg: DictConfig) -> None:
    run(cfg)


def main() -> None:
    """Console-script entrypoint with a friendly check for the configs directory."""
    if not CONFIG_DIR.is_dir():
        raise SystemExit(
            f"Config directory not found at {CONFIG_DIR}.\n"
            "isic2018-train must be run from a repository checkout (the Hydra configs are "
            "not packaged into the installed wheel)."
        )
    _hydra_main()


if __name__ == "__main__":
    main()
