"""Modal app that runs the GPU steps of scripts/gpu/kaggle_run.sh on a cloud GPU.

Prepared, not run (docs/gpu.md, Modal section, and ADR 0019). Running it creates billable
GPU time, so it needs the user's approval first (CLAUDE.md section g). Nothing in this file
creates an account or a secret; the user does that.

Before the first run, the user creates a Modal Secret named ``github-token`` that holds
``GITHUB_TOKEN`` (a fine-grained token with read access to this repository). The token is
never written into this file.

Usage, after approval::

    pip install modal && modal token new
    modal run scripts/gpu/modal_app.py --start 2024-03-01 --end 2024-03-07
    modal volume get aistraj-data results.tgz ./results.tgz

The module has no ``if __name__ == "__main__"`` block: ``modal run`` loads it directly.
"""

import os
import subprocess
from pathlib import Path

import modal

REPO_SLUG = "avianthonf/maritime-trajectory-prediction"
REPO_DIR = "/root/repo"
# Pinned to the version in uv.lock (2.15.0+cpu). The CUDA build comes from PyPI.
TORCH_VERSION = "2.15.0"
# Data and run outputs live on this volume, so a re-run skips finished days and models.
VOLUME_NAME = "aistraj-data"
PERSISTED_DIRS = ("data/interim", "data/processed", "runs")

app = modal.App("aistraj-gpu")
data_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
github_secret = modal.Secret.from_name("github-token")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("uv")
    .run_commands(
        "git clone --depth 1 "
        f"https://x-access-token:$GITHUB_TOKEN@github.com/{REPO_SLUG}.git {REPO_DIR}",
        secrets=[github_secret],
    )
    .run_commands(
        f"cd {REPO_DIR} && uv sync --frozen --no-install-package torch "
        f"&& uv pip install --python .venv torch=={TORCH_VERSION}",
    )
)


@app.function(
    image=image,
    gpu="T4",
    volumes={"/vol": data_volume},
    timeout=6 * 60 * 60,
)
def run_gpu_steps(start: str, end: str, period: str = "main") -> str:
    """Run the Kaggle steps on one T4 and return the archive path on the volume."""
    repo = Path(REPO_DIR)
    for name in PERSISTED_DIRS:
        target = Path("/vol") / name
        target.mkdir(parents=True, exist_ok=True)
        link = repo / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)

    archive = "/vol/results.tgz"
    env = {
        **os.environ,
        "START": start,
        "END": end,
        "PERIOD": period,
        "SKIP_INSTALL": "1",
        "OUT_TGZ": archive,
    }
    subprocess.run(["bash", "scripts/gpu/kaggle_run.sh"], cwd=repo, env=env, check=True)
    data_volume.commit()
    return archive


@app.local_entrypoint()
def main(start: str = "2024-03-01", end: str = "2024-03-07", period: str = "main") -> None:
    archive = run_gpu_steps.remote(start, end, period)
    print(f"results archive on the volume: {archive}")
    print(f"fetch it with: modal volume get {VOLUME_NAME} results.tgz ./results.tgz")
