"""Logging setup: rich console output plus a plain file handler.

Hydra's own job/hydra logging is disabled via defaults-list overrides in ``crossval.yaml``,
so this module is the single place that configures the root logger. ``setup_logging`` is
idempotent — it clears existing root handlers before installing its own — so it is safe to
call more than once (e.g. across Hydra reruns within a process).
"""

from __future__ import annotations

import logging
from pathlib import Path

from rich.logging import RichHandler


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> None:
    """Configure the root logger with a rich console handler and an optional file handler.

    Args:
        level: Logging level name (e.g. ``"INFO"``).
        log_file: Optional path to a log file. Its parent directory is created if needed.
    """
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    console_handler = RichHandler(rich_tracebacks=True, show_path=False)
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))
    root.addHandler(console_handler)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path)
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s - %(message)s"))
        root.addHandler(file_handler)
