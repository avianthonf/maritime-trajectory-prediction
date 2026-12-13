# 0022. Trainer device key

- Status: Accepted
- Date: 2026-12-13

## Context

ADR 0019 sends the planned GPU runs to Kaggle first and requires a trainer change before any
GPU run: the trainer had no `device` key, and the model and batches were never moved off the
CPU. That change is merged in PR #17. It needed three choices that the code alone does not
settle: the default device, what happens when CUDA is requested but missing, and whether the
device is part of the config hash that decides resume.

The hash matters most. `run_config_hash` decides whether a checkpoint can resume (ADR 0015 and
the resume rules in `src/aistraj/train/loop.py`). A GPU session on Kaggle lasts at most 12 hours
(`docs/gpu.md`), and each run resumes from `last.pt`, so a checkpoint written on one device must
be able to resume on another. The CPU runs in this container are sized by ADR 0015 and must keep
working unchanged.

## Options considered

Default device:

1. **`auto`** (chosen): CUDA when `torch.cuda.is_available()`, else CPU. The default config
   files list `device: auto`. See `configs/models/gru.yaml` and `src/aistraj/train/loop.py`.
2. **`cpu`**: the default is always the CPU. A GPU run must pass `--set device=cuda`. See
   `DEFAULTS` in `src/aistraj/train/loop.py`.

Missing CUDA when `cuda` is requested:

3. **Raise** (chosen): `resolve_device` raises `RuntimeError` when `cuda` or `cuda:N` is asked
   for and CUDA is not visible.
4. **Silent fallback to the CPU**: the run continues on the CPU and logs nothing different.
   This is the option that was rejected.

Role of the `device` key in resume:

5. **Run control key** (chosen): `device` is in `RUN_CONTROL_KEYS` and is left out of
   `run_config_hash`, like `name`, `epochs`, `max_minutes` and `threads`.
6. **Part of the hash**: the device changes the hash, so a checkpoint from one device refuses to
   resume on another. This option was rejected.

## Decision

Add `device` with the values `auto` (default), `cpu`, `cuda` and `cuda:N`. `cuda` raises when
CUDA is not visible, and `device` is a run control key that is excluded from the config hash.
Checkpoints are loaded with `map_location="cpu"`. PR #17 implemented this; `docs/gpu.md` describes
the merged behaviour.

## Why

- **`auto` over `cpu`.** A GPU host then uses its GPU without an extra flag, and a CPU host
  behaves exactly as before, so the CPU results are unchanged (tested in `tests/test_trainer.py`).
  The cost is that a run on a GPU host is no longer on the CPU by default. `summary.json` records
  the device, so each run says where it ran.
- **Raise over silent fallback.** A GPU session that does not get a GPU would otherwise run for
  hours on the CPU and look like a normal run, with its budgets and timings wrong. Failing at the
  start costs one restart.
- **Run control key over the hash.** The device only chooses where arithmetic runs, so it does
  not change what is being trained. Putting it in the hash would stop existing checkpoints from
  resuming, and would stop a run from moving between a CPU host and a GPU host. The trade-off is
  that the hash no longer records the device; `summary.json` does.

## Consequences

- Easier: the same config runs on the CPU or a GPU by changing `device` alone; a GPU session can
  resume a checkpoint made on the CPU, and the reverse.
- Harder: on a GPU host, `device=cpu` must be given explicitly to force a CPU run.
- Not verified: the CUDA path has no test that runs on a GPU. The tests cover the CPU path and
  the no-CUDA failure (with `torch.cuda.is_available` patched). The one-epoch GPU smoke run in
  `docs/gpu.md` is the first real check.
- Not measured: whether a CPU run and a GPU run of the same config give the same numbers. Floating
  point on the two devices may differ. Compare them only with a stated tolerance, and say so in
  the report.
- `cuda:N` with N above 0 is accepted by the parser but has not been run on a multi-GPU host.
- ADR numbers 0020 and 0021 are reserved for another branch, so the index has a gap there.
