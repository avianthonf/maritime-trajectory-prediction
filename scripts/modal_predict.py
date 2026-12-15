"""Predict the calib and test windows of a trained run on a Modal GPU, with samples.

Why: the TrAISformer-style model forecasts by autoregressive sampling, 16 samples x 30 steps per
window. On this CPU that is far too slow for the 158k test windows. This script runs the model
once on a GPU and writes ``predictions.npz`` next to its checkpoint on the Volume; the CPU
evaluation (``configs/eval_traisformer.yaml``) reads that file instead of running the model.

What it does:

* Reads ``best.pt`` of ``runs/<run-name>`` from the Volume (where ``scripts/modal_train.py`` puts
  run directories: ``/vol/runs/<run-name>``), and the splits from ``/vol/processed/<data-subdir>``.
* Calls ``predict_with_samples`` for each split, then writes ONE ``predictions.npz`` with, per
  split ``s``: ``s_mu``, ``s_cov``, ``s_best_step_err``, ``s_best_traj_err``, ``s_n`` and
  ``s_y_sha1`` (the SHA-1 of the targets, see ``aistraj.eval.run.y_sha1``). It also holds
  ``n_samples``, ``ms_per_window_s`` and ``config_hash``. The Volume is committed.
* The local entrypoint downloads it to ``runs/<run-name>/predictions.npz`` (``runs/`` is
  git-ignored).

Cost: GPU price per hour x timeout, the same estimate as ``modal_train.py``. It is checked
against the budget still left in ``docs/modal_costs.md`` (the hard cap of $25 minus the running
total), and the launch is refused if the estimate is above that. Log the estimate in
``docs/modal_costs.md`` before the run and the actual cost after it.

Run it once the run's checkpoint is on the Volume::

    uv run modal run scripts/modal_predict.py --run-name v_traisformer_s0 \\
        --data-subdir vessel_773ce47f2150 --splits calib,test --n-samples 16 \\
        --gpu T4 --timeout-min 60

``--data-subdir`` is a plain directory name under ``/processed/``, as in ``modal_train.py``.
"""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER = REPO_ROOT / "docs" / "modal_costs.md"
REMOTE_REPO = "/root/repo"
VOLUME_NAME = "aistraj-data"
VOLUME_MOUNT = "/vol"
# Matches the torch version pinned in uv.lock (2.15.0), as scripts/modal_train.py does.
TORCH_VERSION = "2.15.0"

# Same prices as scripts/modal_train.py: upper bounds in USD per GPU-hour.
GPU_PRICE_PER_HOUR = {"T4": 0.59, "L4": 0.80, "A10G": 1.10}
MAX_TIMEOUT_MIN = 240
HARD_CAP_USD = 25.0  # the project cap, as docs/handoff.md states it
ALLOWED_SPLITS = ("calib", "test")
MAX_N_SAMPLES = 64
PREDICT_BATCH_SIZE = 512
POINT = "mean"
SEED = 0
RUN_NAME_RE = re.compile(r"[A-Za-z0-9._-]+")
DATA_SUBDIR_RE = re.compile(r"[A-Za-z0-9._-]+")
IGNORE_PATTERNS = ["**/__pycache__", "**/*.pyc", "**/.pytest_cache"]
OUTPUT_NAME = "predictions.npz"

app = modal.App("aistraj-predict")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        f"torch=={TORCH_VERSION}",
        "numpy",
        "pandas",
        "pyarrow",
        "pyyaml",
        "scipy",  # aistraj.eval.run imports scipy.stats (y_sha1 is imported from it)
        "scikit-learn",  # imported through aistraj.eval
        "scoringrules",
        "geographiclib",
    )
    .env({"PYTHONPATH": f"{REMOTE_REPO}/src"})
)
# Local directories go last, as in scripts/modal_train.py. The container import runs this module
# again, and it must not look for them there.
if modal.is_local():
    image = (
        image.add_local_dir(REPO_ROOT / "src", f"{REMOTE_REPO}/src", ignore=IGNORE_PATTERNS)
        .add_local_dir(REPO_ROOT / "scripts", f"{REMOTE_REPO}/scripts", ignore=IGNORE_PATTERNS)
        .add_local_dir(REPO_ROOT / "configs", f"{REMOTE_REPO}/configs", ignore=IGNORE_PATTERNS)
    )


# ---------------------------------------------------------------------------
# Pure logic. No Modal calls here, so these functions are unit tested.
# ---------------------------------------------------------------------------


def validate_run_name(run_name: str) -> str:
    if not run_name or not RUN_NAME_RE.fullmatch(run_name):
        raise ValueError(f"run name must use letters, digits, '.', '_' or '-': {run_name!r}")
    return run_name


def validate_data_subdir(data_subdir: str) -> str:
    """A plain directory name under /processed/, as scripts/modal_train.py requires."""
    if not DATA_SUBDIR_RE.fullmatch(data_subdir or ""):
        raise ValueError(f"data_subdir must be a plain directory name, got {data_subdir!r}")
    return data_subdir


def parse_splits(text: str) -> list[str]:
    """Split a comma-separated list such as ``"calib,test"``; only calib and test are allowed."""
    names = [piece.strip() for piece in text.split(",") if piece.strip()]
    if not names:
        raise ValueError("splits must name at least one of " + ", ".join(ALLOWED_SPLITS))
    unknown = [n for n in names if n not in ALLOWED_SPLITS]
    if unknown:
        raise ValueError(f"splits must be among {ALLOWED_SPLITS}, got {unknown}")
    return list(dict.fromkeys(names))  # keep the order, drop repeats


def validate_n_samples(n_samples: int) -> int:
    if isinstance(n_samples, bool) or not isinstance(n_samples, int):
        raise ValueError(f"n_samples must be an integer, got {n_samples!r}")
    if not 1 <= n_samples <= MAX_N_SAMPLES:
        raise ValueError(f"n_samples must be between 1 and {MAX_N_SAMPLES}, got {n_samples}")
    return n_samples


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


def estimate_cost_usd(gpu: str, timeout_min: int) -> float:
    """Upper-bound cost: GPU price per hour x timeout hours."""
    return GPU_PRICE_PER_HOUR[validate_gpu(gpu)] * validate_timeout(timeout_min) / 60.0


def spent_usd(ledger_text: str) -> float:
    """The running total of the last row of the cost ledger (column 7 of its table)."""
    running: float | None = None
    for line in ledger_text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 7:
            continue
        try:
            running = float(cells[6])
        except ValueError:
            continue  # the header, or a row without a number
    if running is None:
        raise ValueError("no running total found in the cost ledger")
    return running


def remaining_budget_usd(ledger_text: str, cap_usd: float = HARD_CAP_USD) -> float:
    """The project cap minus everything already spent, as the ledger records it."""
    return cap_usd - spent_usd(ledger_text)


def check_budget(estimate_usd: float, cap_usd: float) -> None:
    """Refuse one launch whose estimate alone would pass the budget still left.

    Mirrors ``scripts/modal_train.py``: the check is on the single estimate, not on the sum.
    """
    if estimate_usd > cap_usd:
        raise ValueError(
            f"estimated ${estimate_usd:.2f} is above the ${cap_usd:.2f} left in the budget; "
            "shorten the timeout or stop and report the ledger"
        )


def output_keys(split: str) -> list[str]:
    """The npz keys written for one split (the names ``aistraj.eval.run`` reads)."""
    return [
        f"{split}_mu",
        f"{split}_cov",
        f"{split}_best_step_err",
        f"{split}_best_traj_err",
        f"{split}_n",
        f"{split}_y_sha1",
        f"ms_per_window_{split}",
    ]


def target_sha1(Y: Any) -> str:
    """The SHA-1 that ties stored predictions to a split. Same function as the evaluator's."""
    from aistraj.eval.run import y_sha1  # lazy: the local side needs only the helpers above

    return y_sha1(Y)


def output_path(run_name: str) -> str:
    """Where the file sits on the Volume, relative to the Volume root."""
    return f"/runs/{validate_run_name(run_name)}/{OUTPUT_NAME}"


# ---------------------------------------------------------------------------
# Remote side
# ---------------------------------------------------------------------------


@app.function(image=image, gpu="T4", volumes={VOLUME_MOUNT: volume}, timeout=60 * 60)
def predict_remote(run_name: str, data_subdir: str, splits: list[str], n_samples: int) -> dict:
    """Sample the model on each split and write predictions.npz into the run directory."""
    import numpy as np
    import torch

    from aistraj.data.windows import load_windows_npz
    from aistraj.eval.run import _run_history_min
    from aistraj.train.data import WindowDataset
    from aistraj.train.loop import load_model
    from aistraj.train.predict import predict_with_samples

    run_dir = Path(VOLUME_MOUNT) / "runs" / run_name
    data_dir = Path(VOLUME_MOUNT) / "processed" / data_subdir
    best = run_dir / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"{best} is not on the Volume; train the run first")
    ckpt = torch.load(best, map_location="cpu", weights_only=False)
    config_hash = str(ckpt.get("config_hash", ""))
    history_min = _run_history_min(run_dir)
    model = load_model(run_dir, which="best", device="cuda")

    out: dict[str, Any] = {
        "n_samples": np.int64(n_samples),
        "config_hash": np.asarray(config_hash),
    }
    summary: dict[str, Any] = {"n_samples": n_samples, "config_hash": config_hash, "splits": {}}
    for split in splits:
        arrays = load_windows_npz(str(data_dir / f"{split}.npz"))
        n = int(len(arrays["Y"]))
        dataset = WindowDataset(dict(arrays), history_min=history_min)
        pred, ms, best_step, best_traj = predict_with_samples(
            model,
            dataset,
            n_samples=n_samples,
            batch_size=PREDICT_BATCH_SIZE,
            point=POINT,
            device="cuda",
            seed=SEED,
        )
        out[f"{split}_mu"] = np.asarray(pred.mu, dtype=np.float32)
        if pred.cov is not None:
            out[f"{split}_cov"] = np.asarray(pred.cov, dtype=np.float32)
        out[f"{split}_best_step_err"] = np.asarray(best_step, dtype=np.float32)
        out[f"{split}_best_traj_err"] = np.asarray(best_traj, dtype=np.float32)
        out[f"{split}_n"] = np.int64(n)
        out[f"{split}_y_sha1"] = np.asarray(target_sha1(arrays["Y"]))
        out[f"ms_per_window_{split}"] = np.float64(ms)
        summary["splits"][split] = {"n": n, "ms_per_window": float(ms)}

    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / OUTPUT_NAME, **out)
    volume.commit()
    return summary


# ---------------------------------------------------------------------------
# Local side
# ---------------------------------------------------------------------------


def _print_plan(
    run_name: str,
    splits: Sequence[str],
    gpu: str,
    timeout_min: int,
    n_samples: int,
    estimate: float,
    remaining: float,
) -> None:
    print(
        f"run={run_name} splits={','.join(splits)} n_samples={n_samples} gpu={gpu} "
        f"timeout={timeout_min} min estimate=${estimate:.2f} budget left=${remaining:.2f}"
    )
    print("Log this estimate in docs/modal_costs.md before the run.")


@app.local_entrypoint()
def main(
    run_name: str = "",
    data_subdir: str = "",
    splits: str = "calib,test",
    n_samples: int = 16,
    gpu: str = "T4",
    timeout_min: int = 60,
) -> None:
    if not run_name or not data_subdir:
        raise SystemExit("pass --run-name and --data-subdir")
    run_name = validate_run_name(run_name)
    data_subdir = validate_data_subdir(data_subdir)
    split_list = parse_splits(splits)
    n_samples = validate_n_samples(n_samples)
    gpu = validate_gpu(gpu)
    timeout_min = validate_timeout(timeout_min)

    estimate = estimate_cost_usd(gpu, timeout_min)
    remaining = remaining_budget_usd(LEDGER.read_text(encoding="utf-8"))
    check_budget(estimate, remaining)
    _print_plan(run_name, split_list, gpu, timeout_min, n_samples, estimate, remaining)

    summary = predict_remote.with_options(gpu=gpu, timeout=timeout_min * 60).remote(
        run_name, data_subdir, split_list, n_samples
    )
    print(json.dumps({run_name: summary}, indent=2, sort_keys=True), flush=True)

    target = REPO_ROOT / "runs" / run_name / OUTPUT_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        for chunk in volume.read_file(output_path(run_name)):
            handle.write(chunk)
    print(f"downloaded {target}")
