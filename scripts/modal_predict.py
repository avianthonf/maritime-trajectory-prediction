"""Predict the calib and test windows of a trained run on a Modal GPU, with samples.

Why: the TrAISformer-style model forecasts by autoregressive sampling, 16 samples x 30 steps per
window. On this CPU that is far too slow for the 158k test windows. This script runs the model
on a GPU and writes one file per split next to the run's checkpoint on the Volume. The CPU
evaluation (``configs/eval_traisformer.yaml``) reads those files instead of running the model.

What it does:

* Reads ``best.pt`` of ``runs/<run-name>`` from the Volume (where ``scripts/modal_train.py`` puts
  run directories: ``/vol/runs/<run-name>``), and the splits from ``/vol/processed/<data-subdir>``.
* Processes the splits in the order given (calib first by default). Each split is written to
  ``runs/<run-name>/predictions_<split>.npz`` with ``<split>_mu``, ``<split>_cov``,
  ``<split>_best_step_err``, ``<split>_best_traj_err``, ``<split>_n``, ``<split>_y_sha1`` (the
  SHA-1 of the targets, see ``aistraj.eval.run.y_sha1``) and ``ms_per_window_<split>``. Each file
  also holds ``n_samples`` and ``config_hash``. The Volume is committed after each split file.
* A split is done in chunks of ``CHUNK_WINDOWS`` windows. Each finished chunk is saved at once as
  ``predictions_<split>.partNNN.npz`` and the Volume is committed. When every chunk of a split is
  present, they are merged into ``predictions_<split>.npz`` and the parts are deleted.
* Resume: a split whose file already exists is skipped, unless ``--overwrite`` is given (which
  also deletes that split's parts). Chunks whose part exists are not run again.
* The run stops itself ``STOP_MARGIN_MIN`` minutes before its timeout, leaving the finished parts
  on the Volume. Run the same command again to continue.
* ``--limit N`` is a throughput benchmark: only the first N windows of each split are predicted,
  and the files are named ``predictions_<split>_limitN.npz``. The ms per window is printed.
* The local entrypoint downloads the finished split files to ``runs/<run-name>/`` (``runs/`` is
  git-ignored).

Cost: GPU price per hour x timeout, the same estimate as ``modal_train.py``. It is checked
against the budget still left in ``docs/modal_costs.md`` (the hard cap of $25 minus the running
total and the estimates of rows whose actual cost is pending). The launch is refused if the
estimate is above that. Log the estimate in ``docs/modal_costs.md`` before the run and the actual
cost after it.

Run it once the run's checkpoint is on the Volume::

    uv run modal run scripts/modal_predict.py --run-name v_traisformer_s0 \\
        --data-subdir vessel_773ce47f2150 --splits calib,test --n-samples 16 \\
        --gpu T4 --timeout-min 60

``--data-subdir`` is a plain directory name under ``/processed/``, as in ``modal_train.py``.
"""

import json
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import modal
import numpy as np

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
STOP_MARGIN_MIN = 3  # the run stops this long before its Modal timeout
HARD_CAP_USD = 25.0  # the project cap, as docs/handoff.md states it
ALLOWED_SPLITS = ("calib", "test")
MAX_N_SAMPLES = 64
PREDICT_BATCH_SIZE = 512
CHUNK_WINDOWS = 16384  # windows per part file; a finished part survives a timeout
POINT = "mean"
SEED = 0
RUN_NAME_RE = re.compile(r"[A-Za-z0-9._-]+")
DATA_SUBDIR_RE = re.compile(r"[A-Za-z0-9._-]+")
IGNORE_PATTERNS = ["**/__pycache__", "**/*.pyc", "**/.pytest_cache"]
PART_ARRAYS = ("mu", "cov", "best_step_err", "best_traj_err")
PENDING_RE = re.compile(r"^\(?pending\)?$", re.IGNORECASE)
LEADING_NUMBER_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)")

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


def validate_limit(limit: int) -> int:
    """0 means every window. A positive limit is a benchmark over the first N windows."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"limit must be 0 (all windows) or a positive integer, got {limit!r}")
    return limit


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


def stop_after_seconds(timeout_min: int) -> int:
    """Seconds after the start of the run at which it stops itself, STOP_MARGIN_MIN before Modal."""
    timeout_min = validate_timeout(timeout_min)
    if timeout_min <= STOP_MARGIN_MIN:
        raise ValueError(f"timeout_min must be above the {STOP_MARGIN_MIN}-minute stop margin")
    return (timeout_min - STOP_MARGIN_MIN) * 60


def estimate_cost_usd(gpu: str, timeout_min: int) -> float:
    """Upper-bound cost: GPU price per hour x timeout hours."""
    return GPU_PRICE_PER_HOUR[validate_gpu(gpu)] * validate_timeout(timeout_min) / 60.0


def _ledger_rows(ledger_text: str) -> list[list[str]]:
    """The table rows of the cost ledger as lists of stripped cells (header rows included)."""
    rows = []
    for line in ledger_text.splitlines():
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def spent_usd(ledger_text: str) -> float:
    """The running total of the last row of the cost ledger (column 7 of its table)."""
    running: float | None = None
    for cells in _ledger_rows(ledger_text):
        if len(cells) < 7:
            continue
        try:
            running = float(cells[6])
        except ValueError:
            continue  # the header, or a row without a number
    if running is None:
        raise ValueError("no running total found in the cost ledger")
    return running


def pending_estimate_usd(ledger_text: str) -> float:
    """Sum of the estimates of ledger rows whose actual cost is still pending.

    A pending row has no actual cost yet, so the running total does not include it. Its
    estimate (column 5) is the upper bound of what it may still cost, so it is held back.
    """
    total = 0.0
    for cells in _ledger_rows(ledger_text):
        if len(cells) < 7 or not PENDING_RE.match(cells[5]):
            continue
        match = LEADING_NUMBER_RE.match(cells[4])
        if match:
            total += float(match.group(1))
    return total


def remaining_budget_usd(ledger_text: str, cap_usd: float = HARD_CAP_USD) -> float:
    """The cap minus the metered running total minus the estimates of pending rows."""
    return cap_usd - spent_usd(ledger_text) - pending_estimate_usd(ledger_text)


def check_budget(estimate_usd: float, cap_usd: float) -> None:
    """Refuse one launch whose estimate alone would pass the budget still left.

    Mirrors ``scripts/modal_train.py``: the check is on the single estimate, not on the sum.
    """
    if estimate_usd > cap_usd:
        raise ValueError(
            f"estimated ${estimate_usd:.2f} is above the ${cap_usd:.2f} left in the budget; "
            "shorten the timeout or stop and report the ledger"
        )


def split_stem(split: str, limit: int = 0) -> str:
    """File stem of one split: ``predictions_<split>``, or ``predictions_<split>_limitN``."""
    return f"predictions_{split}_limit{limit}" if limit else f"predictions_{split}"


def split_file_name(split: str, limit: int = 0) -> str:
    return split_stem(split, limit) + ".npz"


def part_file_name(split: str, index: int, limit: int = 0) -> str:
    return f"{split_stem(split, limit)}.part{index:03d}.npz"


def plan_chunks(n: int, chunk: int = CHUNK_WINDOWS) -> list[tuple[int, int]]:
    """Half-open ``(start, stop)`` row ranges covering ``range(n)`` in pieces of ``chunk``."""
    if n < 0:
        raise ValueError(f"window count must not be negative, got {n}")
    if chunk < 1:
        raise ValueError(f"chunk must be at least 1, got {chunk}")
    return [(start, min(start + chunk, n)) for start in range(0, n, chunk)]


def done_part_indices(names: Iterable[str], split: str, limit: int = 0) -> set[int]:
    """Chunk indices that already have a part file among ``names`` (a directory listing)."""
    prefix = split_stem(split, limit) + ".part"
    done: set[int] = set()
    for name in names:
        if name.startswith(prefix) and name.endswith(".npz"):
            digits = name[len(prefix) : -len(".npz")]
            if digits.isdigit():
                done.add(int(digits))
    return done


def pending_part_indices(n_chunks: int, done: Iterable[int]) -> list[int]:
    """Chunk indices still to run, in order."""
    finished = set(done)
    return [i for i in range(n_chunks) if i not in finished]


def is_split_complete(n_chunks: int, done: Iterable[int]) -> bool:
    return set(range(n_chunks)) <= set(done)


def slice_arrays(arrays: Mapping[str, Any], start: int, stop: int, n_total: int) -> dict[str, Any]:
    """Rows ``start:stop`` of every per-window array. Other arrays pass through unchanged."""
    out: dict[str, Any] = {}
    for key, value in arrays.items():
        arr = np.asarray(value)
        if arr.ndim >= 1 and arr.shape[0] == n_total:
            out[key] = arr[start:stop]
        else:
            out[key] = arr
    return out


def combine_ms_per_window(parts: Sequence[tuple[int, float]]) -> float:
    """Mean ms per window over chunks, weighted by the number of windows in each chunk."""
    total = sum(n for n, _ in parts)
    if total == 0:
        return 0.0
    return sum(n * ms for n, ms in parts) / total


def merge_parts(
    parts: Sequence[Mapping[str, Any]],
    split: str,
    y_sha1: str,
    n_samples: int,
    config_hash: str,
) -> dict[str, Any]:
    """Concatenate the chunk parts of one split into the arrays of its ``predictions_<split>.npz``.

    Every part must come from the same model and sampling settings. A part from another
    ``config_hash`` or ``n_samples`` means the directory mixes runs, so it is refused.
    """
    if not parts:
        raise ValueError(f"no parts to merge for split {split!r}")
    for part in parts:
        if int(part["n_samples"]) != n_samples or str(part["config_hash"]) != config_hash:
            raise ValueError(
                f"part of split {split!r} was made with another model or n_samples; "
                "rerun with --overwrite to start the split again"
            )
    out: dict[str, Any] = {
        f"{split}_{key}": np.concatenate([np.asarray(p[key]) for p in parts], axis=0)
        for key in PART_ARRAYS
    }
    timed = [(int(p["n"]), float(p["ms_per_window"])) for p in parts]
    out[f"{split}_n"] = np.int64(sum(n for n, _ in timed))
    out[f"{split}_y_sha1"] = np.asarray(y_sha1)
    out[f"ms_per_window_{split}"] = np.float64(combine_ms_per_window(timed))
    out["n_samples"] = np.int64(n_samples)
    out["config_hash"] = np.asarray(config_hash)
    return out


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


def output_path(run_name: str, split: str, limit: int = 0) -> str:
    """Where a split file sits on the Volume, relative to the Volume root."""
    return f"/runs/{validate_run_name(run_name)}/{split_file_name(split, limit)}"


# ---------------------------------------------------------------------------
# Remote side
# ---------------------------------------------------------------------------


@app.function(image=image, gpu="T4", volumes={VOLUME_MOUNT: volume}, timeout=60 * 60)
def predict_remote(
    run_name: str,
    data_subdir: str,
    splits: list[str],
    n_samples: int,
    limit: int = 0,
    overwrite: bool = False,
    stop_after_s: int = 60 * (60 - STOP_MARGIN_MIN),
) -> dict:
    """Sample the model on each split, chunk by chunk, and write one file per split."""
    import torch

    from aistraj.data.windows import load_windows_npz
    from aistraj.eval.run import _run_history_min
    from aistraj.train.data import WindowDataset
    from aistraj.train.loop import load_model
    from aistraj.train.predict import predict_with_samples

    started = time.monotonic()
    deadline = started + stop_after_s
    run_dir = Path(VOLUME_MOUNT) / "runs" / run_name
    data_dir = Path(VOLUME_MOUNT) / "processed" / data_subdir
    best = run_dir / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"{best} is not on the Volume; train the run first")
    ckpt = torch.load(best, map_location="cpu", weights_only=False)
    config_hash = str(ckpt.get("config_hash", ""))
    history_min = _run_history_min(run_dir)
    model = load_model(run_dir, which="best", device="cuda")

    summary: dict[str, Any] = {
        "n_samples": n_samples,
        "config_hash": config_hash,
        "limit": limit,
        "splits": {},
        "files": [],
        "stopped_early": False,
    }
    slowest_part_s = 0.0  # a part starts only if one more of the same length still fits
    for split in splits:
        final_name = split_file_name(split, limit)
        final = run_dir / final_name
        if final.exists() and not overwrite:
            summary["splits"][split] = {"status": "exists"}
            summary["files"].append(final_name)
            continue
        if overwrite:
            for name in list(run_dir.glob(f"{split_stem(split, limit)}.part*.npz")):
                name.unlink()

        arrays = load_windows_npz(str(data_dir / f"{split}.npz"))
        n_total = len(arrays["Y"])
        n = min(limit, n_total) if limit else n_total
        if n == 0:
            raise ValueError(f"split {split!r} has no windows")
        arrays = slice_arrays(arrays, 0, n, n_total)
        y_sha1 = target_sha1(arrays["Y"])
        chunks = plan_chunks(n)
        done = done_part_indices([p.name for p in run_dir.glob("*.npz")], split, limit)

        for idx in pending_part_indices(len(chunks), done):
            if time.monotonic() + slowest_part_s > deadline:
                summary["stopped_early"] = True
                break
            start, stop = chunks[idx]
            t0 = time.monotonic()
            part_data = WindowDataset(slice_arrays(arrays, start, stop, n), history_min=history_min)
            # The seed depends on the chunk's first window, so a resumed part draws the same
            # samples as it would have in an uninterrupted run.
            pred, ms, best_step, best_traj = predict_with_samples(
                model,
                part_data,
                n_samples=n_samples,
                batch_size=PREDICT_BATCH_SIZE,
                point=POINT,
                device="cuda",
                seed=SEED + start,
            )
            part = run_dir / part_file_name(split, idx, limit)
            tmp = part.with_name(part.stem + ".tmp.npz")
            np.savez_compressed(
                tmp,
                mu=np.asarray(pred.mu, dtype=np.float32),
                cov=np.asarray(pred.cov, dtype=np.float32),
                best_step_err=np.asarray(best_step, dtype=np.float32),
                best_traj_err=np.asarray(best_traj, dtype=np.float32),
                n=np.int64(stop - start),
                ms_per_window=np.float64(ms),
                n_samples=np.int64(n_samples),
                config_hash=np.asarray(config_hash),
            )
            tmp.replace(part)
            volume.commit()
            slowest_part_s = max(slowest_part_s, time.monotonic() - t0)
            print(f"{split} part {idx + 1}/{len(chunks)}: {ms:.3f} ms/window", flush=True)

        done = done_part_indices([p.name for p in run_dir.glob("*.npz")], split, limit)
        if not is_split_complete(len(chunks), done):
            summary["splits"][split] = {"status": "partial", "parts_done": len(done)}
            break  # leave the parts for the next run; later splits wait for this one

        parts = []
        for idx in range(len(chunks)):
            with np.load(run_dir / part_file_name(split, idx, limit)) as z:
                parts.append({k: z[k] for k in z.files})
        merged = merge_parts(parts, split, y_sha1, n_samples, config_hash)
        tmp_final = final.with_name(final.stem + ".tmp.npz")
        np.savez_compressed(tmp_final, **merged)
        tmp_final.replace(final)
        for idx in range(len(chunks)):
            (run_dir / part_file_name(split, idx, limit)).unlink()
        volume.commit()
        ms_split = float(merged[f"ms_per_window_{split}"])
        summary["splits"][split] = {"status": "done", "n": n, "ms_per_window": ms_split}
        summary["files"].append(final_name)

    summary["elapsed_s"] = round(time.monotonic() - started, 1)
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
    limit: int,
    estimate: float,
    remaining: float,
) -> None:
    scope = f"limit={limit} windows" if limit else "all windows"
    print(
        f"run={run_name} splits={','.join(splits)} n_samples={n_samples} gpu={gpu} "
        f"timeout={timeout_min} min ({scope}) estimate=${estimate:.2f} "
        f"budget left=${remaining:.2f}"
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
    limit: int = 0,
    overwrite: bool = False,
) -> None:
    if not run_name or not data_subdir:
        raise SystemExit("pass --run-name and --data-subdir")
    run_name = validate_run_name(run_name)
    data_subdir = validate_data_subdir(data_subdir)
    split_list = parse_splits(splits)
    n_samples = validate_n_samples(n_samples)
    gpu = validate_gpu(gpu)
    timeout_min = validate_timeout(timeout_min)
    limit = validate_limit(limit)
    stop_after = stop_after_seconds(timeout_min)

    estimate = estimate_cost_usd(gpu, timeout_min)
    remaining = remaining_budget_usd(LEDGER.read_text(encoding="utf-8"))
    check_budget(estimate, remaining)
    _print_plan(run_name, split_list, gpu, timeout_min, n_samples, limit, estimate, remaining)

    summary = predict_remote.with_options(gpu=gpu, timeout=timeout_min * 60).remote(
        run_name, data_subdir, split_list, n_samples, limit, overwrite, stop_after
    )
    print(json.dumps({run_name: summary}, indent=2, sort_keys=True), flush=True)
    if limit:
        for split in split_list:
            info = summary["splits"].get(split, {})
            if "ms_per_window" in info:
                print(
                    f"benchmark {split}: {info['ms_per_window']:.3f} ms/window "
                    f"over {info['n']} windows (n_samples={n_samples}, gpu={gpu})"
                )
    if summary["stopped_early"]:
        print("Stopped before the timeout. Run the same command again to resume.")

    local_dir = REPO_ROOT / "runs" / run_name
    local_dir.mkdir(parents=True, exist_ok=True)
    for split in split_list:
        if split_file_name(split, limit) not in summary["files"]:
            continue  # this split is not finished yet, its parts stay on the Volume
        target = local_dir / split_file_name(split, limit)
        with target.open("wb") as handle:
            for chunk in volume.read_file(output_path(run_name, split, limit)):
                handle.write(chunk)
        print(f"downloaded {target}")
