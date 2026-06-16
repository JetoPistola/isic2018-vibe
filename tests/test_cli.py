import shutil
import subprocess
from pathlib import Path

import pytest

from isic2018.train import CONFIG_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.slow


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv not on PATH")
@pytest.mark.skipif(not CONFIG_DIR.is_dir(), reason="configs/ not present (not a repo checkout)")
def test_console_script_runs(tmp_path: Path) -> None:
    """End-to-end check of the installed console script from a repo checkout."""
    result = subprocess.run(
        [
            "uv",
            "run",
            "isic2018-train",
            "trainer=fast_dev_run",
            # Pin the device profile and execution device so the run is host-independent.
            "device=cpu",
            "trainer.accelerator=cpu",
            "trainer.devices=1",
            "logger=none",
            "model.encoder_weights=null",
            "image_size=64",
            "data.batch_size=2",
            "data.num_workers=0",
            f"hydra.run.dir={tmp_path}",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
