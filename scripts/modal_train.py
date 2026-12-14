"""Run scripts/train.py on a Modal GPU, with checkpoints on a Modal Volume.

Why: GPU training to convergence. Each run writes ``last.pt`` to the Volume after every epoch
and the trainer stops itself ``5`` minutes before the Modal timeout (``max_minutes``), so a
timeout never loses a run: re-launching the same command resumes from the volume.

What it does:

* Ships the local ``src/``, ``scripts/`` and ``configs/`` into the image, so no GitHub token or
  Modal secret is needed (ADR 0019 used a clone instead; this does not).
* Runs one remote function, ``train_remote``, per job. Its ``runs/`` is a symlink to the
  Volume, and a background thread commits the Volume every 5 minutes.
* Prints a cost estimate before launching (GPU price per hour x timeout x jobs). Log it in
  ``docs/modal_costs.md`` before the run, and log the actual cost after it. Hard cap: $25.
* Downloads ``best.pt``, ``summary.json``, ``metrics.csv`` and ``config.yaml`` (and any other
  ``*.json``) to the local ``runs/<name>/``. ``last.pt`` stays on the Volume.

Setup, once (the processed split files go to the Volume, under ``/processed/<hash>/``)::

    uv run modal volume put aistraj-data data/processed/<hash> /processed/<hash>

Single run::

    uv run modal run scripts/modal_train.py --config configs/models/gru.yaml \\
        --data-subdir <hash> --sets "name=gru_s0;seed=0" --gpu T4 --timeout-min 60

Several runs in parallel, from a YAML list of jobs (``gpu`` and ``timeout_min`` are optional)::

    # jobs.yaml
    # - config: configs/models/gru.yaml
    #   data_subdir: <hash>
    #   sets: ["name=gru_s0", "seed=0"]
    uv run modal run scripts/modal_train.py --jobs jobs.yaml

Run-control keys (``name``, ``epochs``, ``max_minutes``, ``threads``, ``device``) do not change
the config hash, so a run can be extended by raising ``epochs`` and re-launched. ``max_minutes``
is set automatically to ``timeout_min - 5`` unless ``--sets`` already has a ``max_minutes=`` key.

The container proxy needs the ``modal[api-proxy-support]`` extra, which is already in the dev
dependencies (pyproject.toml).
"""

import json
import re
import subprocess
import sys
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import modal
import yaml
from modal.volume import FileEntryType

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_REPO = "/root/repo"
VOLUME_NAME = "aistraj-data"
VOLUME_MOUNT = "/vol"
# Matches the torch version pinned in uv.lock (2.15.0). The Linux wheel from PyPI is the CUDA build.
TORCH_VERSION = "2.15.0"

# Upper-bound estimates, in USD per GPU-hour, for the cost line printed before each launch.
# They are deliberately high so the estimate never understates the spend. The real rate is on
# the Modal dashboard (Usage) and is logged in docs/modal_costs.md after the run.
GPU_PRICE_PER_HOUR = {"T4": 0.59, "L4": 0.80, "A10G": 1.10}
MAX_TIMEOUT_MIN = 240
MAX_MINUTES_MARGIN_MIN = 5
HARD_CAP_USD = 25.0
COMMIT_EVERY_SECONDS = 300
ARTIFACT_NAMES = ("best.pt", "summary.json", "metrics.csv", "config.yaml")
JOB_KEYS = frozenset({"config", "data_subdir", "sets", "gpu", "timeout_min"})
RUN_NAME_RE = re.compile(r"[A-Za-z0-9._-]+")
DATA_SUBDIR_RE = re.compile(r"[A-Za-z0-9._-]+")
IGNORE_PATTERNS = ["**/__pycache__", "**/*.pyc", "**/.pytest_cache"]

app = modal.App("aistraj-train")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        f"torch=={TORCH_VERSION}",
        "numpy",
        "pandas",
        "pyarrow",
        "pyyaml",
        "scoringrules",
        "geographiclib",
    )
    .env({"PYTHONPATH": f"{REMOTE_REPO}/src"})
)
# Local directories go last. They are only needed where the image is built, so the container
# import (which runs this module again) does not look for them.
if modal.is_local():
    image = (
        image.add_local_dir(REPO_ROOT / "src", f"{REMOTE_REPO}/src", ignore=IGNORE_PATTERNS)
        .add_local_dir(REPO_ROOT / "scripts", f"{REMOTE_REPO}/scripts", ignore=IGNORE_PATTERNS)
        .add_local_dir(REPO_ROOT / "configs", f"{REMOTE_REPO}/configs", ignore=IGNORE_PATTERNS)
    )


@dataclass(frozen=True)
class JobSpec:
    """One training job, validated. ``overrides`` already contains ``max_minutes``."""

    config: str
    data_subdir: str
    overrides: tuple[str, ...]
    gpu: str
    timeout_min: int

    @property
    def cost_estimate_usd(self) -> float:
        return GPU_PRICE_PER_HOUR[self.gpu] * self.timeout_min / 60.0


# ---------------------------------------------------------------------------
# Pure logic. No Modal calls here, so these functions are unit tested.
# ---------------------------------------------------------------------------


def override_key(item: str) -> str:
    """Return the dotted key of a ``key=value`` override."""
    return item.partition("=")[0]


def validate_overrides(items: Iterable[str]) -> list[str]:
    """Check that every item is ``key=value`` with a non-empty key and a value part."""
    out: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise ValueError(f"override must be a string, got {item!r}")
        key, sep, _ = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"override must look like key=value, got {item!r}")
        out.append(item.strip())
    return out


def parse_sets(sets: str) -> list[str]:
    """Split a ``;``-separated list such as ``"name=gru_s0;seed=0"`` into overrides."""
    pieces = [piece.strip() for piece in sets.split(";")]
    return validate_overrides(piece for piece in pieces if piece)


def validate_gpu(gpu: str) -> str:
    if gpu not in GPU_PRICE_PER_HOUR:
        allowed = ", ".join(GPU_PRICE_PER_HOUR)
        raise ValueError(f"gpu must be one of {allowed}, got {gpu!r}")
    return gpu


def validate_timeout(timeout_min: int) -> int:
    if isinstance(timeout_min, bool) or not isinstance(timeout_min, int):
        raise ValueError(f"timeout_min must be an integer, got {timeout_min!r}")
    if not 1 <= timeout_min <= MAX_TIMEOUT_MIN:
        raise ValueError(f"timeout_min must be between 1 and {MAX_TIMEOUT_MIN}, got {timeout_min}")
    return timeout_min


def with_max_minutes(overrides: Sequence[str], timeout_min: int) -> list[str]:
    """Add ``max_minutes=timeout_min-5`` so the trainer stops and saves before Modal kills it.

    An explicit ``max_minutes=`` override from the user is kept as it is.
    """
    out = list(overrides)
    if any(override_key(item) == "max_minutes" for item in out):
        return out
    margin = timeout_min - MAX_MINUTES_MARGIN_MIN
    if margin < 1:
        raise ValueError(
            f"timeout_min={timeout_min} leaves no room for max_minutes "
            f"(needs at least {MAX_MINUTES_MARGIN_MIN + 1}); pass max_minutes= explicitly"
        )
    out.append(f"max_minutes={margin}")
    return out


def validate_config_rel(config: str) -> str:
    """The config path is relative to the repo root and must be a YAML file inside it."""
    path = PurePosixPath(config)
    if not config or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"config must be a relative path inside the repo, got {config!r}")
    if path.suffix not in (".yaml", ".yml"):
        raise ValueError(f"config must be a .yaml file, got {config!r}")
    return config


def validate_data_subdir(data_subdir: str) -> str:
    if not DATA_SUBDIR_RE.fullmatch(data_subdir or ""):
        raise ValueError(f"data_subdir must be a plain directory name, got {data_subdir!r}")
    return data_subdir


def make_job(
    config: str,
    data_subdir: str,
    overrides: Sequence[str],
    gpu: str,
    timeout_min: int,
) -> JobSpec:
    """Validate one job and add the automatic ``max_minutes`` override."""
    timeout_min = validate_timeout(timeout_min)
    return JobSpec(
        config=validate_config_rel(config),
        data_subdir=validate_data_subdir(data_subdir),
        overrides=tuple(with_max_minutes(validate_overrides(overrides), timeout_min)),
        gpu=validate_gpu(gpu),
        timeout_min=timeout_min,
    )


def parse_jobs(
    text: str, *, default_gpu: str = "T4", default_timeout_min: int = 60
) -> list[JobSpec]:
    """Parse a YAML list of jobs with keys config, data_subdir, sets, gpu, timeout_min."""
    data = yaml.safe_load(text)
    if not isinstance(data, list) or not data:
        raise ValueError("the jobs file must be a non-empty YAML list of jobs")
    specs: list[JobSpec] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"job {index} must be a mapping, got {type(item).__name__}")
        unknown = set(item) - JOB_KEYS
        if unknown:
            raise ValueError(f"job {index} has unknown keys: {sorted(unknown)}")
        if not item.get("config") or not item.get("data_subdir"):
            raise ValueError(f"job {index} needs both config and data_subdir")
        sets = item.get("sets") or []
        if not isinstance(sets, list):
            raise ValueError(f"job {index}: sets must be a list of key=value strings")
        specs.append(
            make_job(
                str(item["config"]),
                str(item["data_subdir"]),
                sets,
                str(item.get("gpu", default_gpu)),
                item.get("timeout_min", default_timeout_min),
            )
        )
    return specs


def compute_run_name(config_name: str | None, overrides: Sequence[str]) -> str:
    """The run name, as ``train.py`` computes it: the last ``name=`` override wins."""
    name: Any = config_name if config_name is not None else "run"
    for item in overrides:
        if override_key(item) == "name":
            name = yaml.safe_load(item.partition("=")[2])
    name = str(name)
    if not RUN_NAME_RE.fullmatch(name):
        raise ValueError(f"run name must use letters, digits, '.', '_' or '-': {name!r}")
    return name


def read_config_name(path: Path) -> str | None:
    """Read the ``name`` field of a YAML config file (None when absent)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    value = data.get("name")
    return None if value is None else str(value)


def estimate_cost_usd(jobs: Sequence[JobSpec]) -> float:
    """Upper-bound cost: GPU price per hour x timeout hours, summed over the jobs."""
    return sum(job.cost_estimate_usd for job in jobs)


def check_budget(estimate_usd: float, cap_usd: float = HARD_CAP_USD) -> None:
    """Refuse one launch whose estimate alone would pass the project's hard cap."""
    if estimate_usd > cap_usd:
        raise ValueError(
            f"estimated ${estimate_usd:.2f} is above the ${cap_usd:.2f} hard cap; split the run"
        )


def select_artifacts(names: Iterable[str]) -> list[str]:
    """Pick the files to download. ``last.pt`` and other checkpoints are never selected."""
    wanted: list[str] = []
    for name in names:
        base = PurePosixPath(name).name
        if base in ARTIFACT_NAMES or base.endswith(".json"):
            wanted.append(base)
    return sorted(set(wanted))


def trainer_args(config_abs: str, data_dir: str, overrides: Sequence[str]) -> list[str]:
    """Arguments for ``scripts/train.py`` on the remote side. ``device=cuda`` is always set."""
    args = ["--config", config_abs, "--data-dir", data_dir, "--set", "device=cuda"]
    for item in overrides:
        args += ["--set", item]
    return args


# ---------------------------------------------------------------------------
# Remote side
# ---------------------------------------------------------------------------


@app.function(
    image=image,
    gpu="T4",
    volumes={VOLUME_MOUNT: volume},
    timeout=60 * 60,
)
def train_remote(config_rel: str, overrides: list[str], data_subdir: str) -> dict:
    """Run ``train.py`` for one config on the GPU and return its ``summary.json``."""
    repo = Path(REMOTE_REPO)
    vol_runs = Path(VOLUME_MOUNT) / "runs"
    vol_runs.mkdir(parents=True, exist_ok=True)
    link = repo / "runs"
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise RuntimeError(f"{link} exists and is not a symlink; refusing to replace it")
    link.symlink_to(vol_runs, target_is_directory=True)

    config_abs = f"{REMOTE_REPO}/{config_rel}"
    data_dir = f"{VOLUME_MOUNT}/processed/{data_subdir}"
    name = compute_run_name(read_config_name(repo / config_rel), overrides)
    cmd = [
        sys.executable,
        "-u",
        f"{REMOTE_REPO}/scripts/train.py",
        *trainer_args(config_abs, data_dir, overrides),
    ]

    stop = threading.Event()

    def commit_quietly() -> None:
        try:
            volume.commit()
        except Exception as exc:  # a failed commit must not kill the training run
            print(f"volume commit failed: {exc}", flush=True)

    def commit_loop() -> None:
        while not stop.wait(COMMIT_EVERY_SECONDS):
            commit_quietly()

    committer = threading.Thread(target=commit_loop, daemon=True)
    committer.start()
    try:
        # Output is not captured: it streams to the Modal logs while training runs.
        proc = subprocess.run(cmd, cwd=REMOTE_REPO, check=False)
    finally:
        stop.set()
        committer.join()
        commit_quietly()

    if proc.returncode != 0:
        raise RuntimeError(f"train.py exited with status {proc.returncode} for run {name}")
    summary_file = repo / "runs" / name / "summary.json"
    return json.loads(summary_file.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Local side
# ---------------------------------------------------------------------------


def download_artifacts(name: str, dest_root: Path) -> list[Path]:
    """Copy the selected run files from the Volume to ``dest_root/<name>/``."""
    remote_dir = f"/runs/{name}"
    entries = volume.listdir(remote_dir)
    names = [entry.path for entry in entries if entry.type == FileEntryType.FILE]
    dest = dest_root / name
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for base in select_artifacts(names):
        target = dest / base
        with target.open("wb") as handle:
            for chunk in volume.read_file(f"{remote_dir}/{base}"):
                handle.write(chunk)
        written.append(target)
    return written


def _local_run_name(job: JobSpec) -> str:
    config_path = REPO_ROOT / job.config
    if not config_path.is_file():
        raise SystemExit(f"config not found in the repo: {job.config}")
    return compute_run_name(read_config_name(config_path), job.overrides)


def _print_plan(jobs: Sequence[JobSpec], names: Sequence[str], estimate: float) -> None:
    for job, name in zip(jobs, names, strict=True):
        print(
            f"job {name}: config={job.config} data_subdir={job.data_subdir} "
            f"gpu={job.gpu} timeout={job.timeout_min} min "
            f"estimate=${job.cost_estimate_usd:.2f} overrides={list(job.overrides)}"
        )
    print(f"Estimated cost (upper bound, {len(jobs)} job(s)): ${estimate:.2f}")
    print("Log this estimate in docs/modal_costs.md before the run.")


@app.local_entrypoint()
def main(
    config: str = "",
    data_subdir: str = "",
    sets: str = "",
    gpu: str = "T4",
    timeout_min: int = 60,
    jobs: str = "",
) -> None:
    if jobs:
        specs = parse_jobs(
            Path(jobs).read_text(encoding="utf-8"), default_gpu=gpu, default_timeout_min=timeout_min
        )
    else:
        if not config or not data_subdir:
            raise SystemExit("pass --config and --data-subdir, or --jobs <file>")
        specs = [make_job(config, data_subdir, parse_sets(sets), gpu, timeout_min)]

    names = [_local_run_name(job) for job in specs]
    estimate = estimate_cost_usd(specs)
    check_budget(estimate)
    _print_plan(specs, names, estimate)

    handles = [
        train_remote.with_options(gpu=job.gpu, timeout=job.timeout_min * 60).spawn(
            job.config, list(job.overrides), job.data_subdir
        )
        for job in specs
    ]
    failed: list[str] = []
    for name, handle in zip(names, handles, strict=True):
        try:
            summary = handle.get()
        except Exception as exc:  # report each job; the others still download
            print(f"FAILED {name}: {exc}", flush=True)
            failed.append(name)
            continue
        print(json.dumps({name: summary}, indent=2, sort_keys=True), flush=True)
        for path in download_artifacts(name, REPO_ROOT / "runs"):
            print(f"downloaded {path}")
    if failed:
        raise SystemExit(f"{len(failed)} job(s) failed: {', '.join(failed)}")
