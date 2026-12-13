"""Window datasets and loaders over the ``.npz`` files written by ``windows.py``.

Each split file (``train.npz``, ``val_es.npz``, ``calib.npz``, ``test.npz``) holds
``X_seq`` (N, H, 6), ``X_static`` (N, 10), ``Y`` (N, T, 2) and ``Y_cv`` (N, T, 2) in metres
in the heading frame (ADR 0007). ``WindowDataset`` adds ``target_resid = (Y - Y_cv) / 100``,
which is the quantity the networks predict (see ``aistraj.models.heads``).

Options used by the experiments:

* ``history_min``: keep only the last ``history_min`` steps of ``X_seq`` (the history-length
  ablation). The time feature (column 5) is left as it is. It stays relative to the anchor,
  so it keeps its meaning and only the range of the earlier steps shrinks.
* ``max_windows``: a seeded random subsample without replacement. The indices are sorted so
  the order of the remaining windows does not change. Used when a run would exceed its
  budget (ADR 0015). The cut is recorded in the run config.
* ``ship_groups``: keep only windows whose ``ship_group`` is in the list (the transfer
  experiment, ADR 0016).
* ``train_fraction``: a seeded random subsample of the (already filtered) windows, the
  fraction kept, drawn before ``max_windows``. The transfer experiment uses 0.1 (ADR 0016).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from aistraj.data.windows import load_windows_npz

STEP_MIN = 1  # windows are sampled every 60 s (WindowConfig.interval_s)
TARGET_SCALE_M = 100.0


class WindowDataset(Dataset):
    """Windows as float32 tensors.

    ``__getitem__`` returns ``(x_seq, x_static, y, y_cv, target_resid)``, each without the
    batch axis. ``source`` is a path to an ``.npz`` file or a mapping of the same arrays.
    """

    def __init__(
        self,
        source: str | Path | Mapping[str, np.ndarray],
        *,
        history_min: int | None = None,
        max_windows: int | None = None,
        seed: int = 0,
        ship_groups: Sequence[str] | None = None,
        train_fraction: float | None = None,
    ) -> None:
        arrays = (
            load_windows_npz(str(source))
            if isinstance(source, (str, Path))
            else {k: np.asarray(v) for k, v in source.items()}
        )
        x_seq = arrays["X_seq"]
        x_static = arrays["X_static"]
        y = arrays["Y"]
        y_cv = arrays["Y_cv"]
        groups = arrays.get("ship_group")

        keep = np.arange(len(x_seq))
        if ship_groups is not None:
            if groups is None:
                raise ValueError("ship_groups needs the ship_group array in the windows")
            wanted = np.isin(groups.astype(str), list(ship_groups))
            keep = keep[wanted[keep]]
        if train_fraction is not None:
            if not 0.0 < train_fraction <= 1.0:
                raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}")
            n_keep = max(1, round(train_fraction * len(keep)))
            if n_keep < len(keep):
                rng = np.random.default_rng(seed)
                keep = np.sort(rng.choice(keep, size=n_keep, replace=False))
        if max_windows is not None and max_windows < len(keep):
            rng = np.random.default_rng(seed)
            keep = np.sort(rng.choice(keep, size=max_windows, replace=False))

        x_seq = x_seq[keep]
        if history_min is not None:
            steps = history_min // STEP_MIN
            if not 1 <= steps <= x_seq.shape[1]:
                raise ValueError(
                    f"history_min={history_min} must be between 1 and {x_seq.shape[1]} minutes"
                )
            x_seq = x_seq[:, -steps:]

        self.x_seq = torch.as_tensor(np.ascontiguousarray(x_seq), dtype=torch.float32)
        self.x_static = torch.as_tensor(x_static[keep], dtype=torch.float32)
        self.y = torch.as_tensor(y[keep], dtype=torch.float32)
        self.y_cv = torch.as_tensor(y_cv[keep], dtype=torch.float32)
        self.target_resid = (self.y - self.y_cv) / TARGET_SCALE_M

    def __len__(self) -> int:
        return self.x_seq.shape[0]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, ...]:
        return (
            self.x_seq[i],
            self.x_static[i],
            self.y[i],
            self.y_cv[i],
            self.target_resid[i],
        )


def split_path(data_dir: str | Path, split: str) -> Path:
    """Path of one split file, ``<data_dir>/<split>.npz``."""
    return Path(data_dir) / f"{split}.npz"


def make_loader(
    dataset: Dataset,
    batch_size: int,
    *,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """DataLoader in the main process (no workers, so the order is reproducible).

    Pass a seeded ``generator`` to make the shuffle order depend only on that generator.
    The loop reseeds it at the start of each epoch, so a resumed run sees the same batches.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )
