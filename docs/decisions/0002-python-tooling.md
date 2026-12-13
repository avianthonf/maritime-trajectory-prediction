# 0002. Python tooling

- Status: Accepted
- Date: 2026-12-13

## Context

The project is a Python package (`src/aistraj/`) with tests, scripts, configs, PyTorch
models and a demo app. It runs on a 4-core CPU machine with no GPU and no swap (see
`docs/environment.md`). Continuous integration (GitHub Actions) must stay under 5 minutes
and must run on a tiny synthetic sample, not on the real AIS data. Contributors and
Claude subagents must get the same environment with one command.

## Decisions covered by this ADR

1. Package and environment manager.
2. Linter and formatter.
3. Test runner.
4. Local hooks.
5. Continuous integration.
6. Source of the PyTorch wheel.

## 1. Package and environment manager

Options considered:

1. **uv**: fast resolver and installer, lock file, manages the Python version and the
   virtual environment. <https://docs.astral.sh/uv/>
2. **pip with requirements.txt**: universal, but the lock is manual and resolution is slow
   for large dependency sets such as torch. <https://pip.pypa.io/>
3. **Poetry**: lock file and packaging in one tool, slower and with its own config format.
   <https://python-poetry.org/>

Decision: **uv**, with `pyproject.toml` as the single source of dependencies and `uv.lock`
committed. `uv sync` is the one command that creates the environment.

## 2. Linter and formatter

Options considered:

1. **ruff**: one fast tool for linting and formatting, configured in `pyproject.toml`.
   <https://docs.astral.sh/ruff/>
2. **black plus flake8**: two tools with overlapping rules and two configs. Black
   <https://black.readthedocs.io/>, flake8 <https://flake8.pycqa.org/>.

Decision: **ruff** for both lint and format. `make lint` runs the lint and the format check.

## 3. Test runner

Decision: **pytest**, <https://docs.pytest.org/>. Tests marked `slow` are excluded from the
default run: `make test` is `uv run pytest -m "not slow"`. Unit tests run on
`data/sample/` and need no network.

## 4. Local hooks

Decision: **pre-commit**, <https://pre-commit.com/>, running ruff and basic file checks
(trailing whitespace, large files, merge markers). `uv run pre-commit run --all-files` is
the check before a merge. Hooks run the same ruff version that `uv` locks.

## 5. Continuous integration

Decision: **GitHub Actions**, <https://docs.github.com/actions>, on pull requests into
`main`. The job installs with `uv sync`, runs lint and `make test` on the tiny synthetic
sample, and has a time limit. It must finish in under 5 minutes. Anything that needs the
real AIS data or a long training run is marked `slow` and does not run in CI.

## 6. PyTorch wheel

Decision: install the **CPU-only torch wheel** from <https://download.pytorch.org/whl/cpu>,
because the machine has no GPU (see `docs/environment.md`). The CPU wheel avoids pulling
the CUDA runtime, which keeps installs and CI runs small. The index URL is set once in
`pyproject.toml`. GPU work, if needed, is a separate environment described in `docs/gpu.md`.

## Why

- uv gives a lock file and a fast install in one tool, which matters for CI time and for
  reproducing a run after the ephemeral container is reclaimed.
- ruff replaces two tools with one config, so there is one place to change a rule.
- A CPU-only torch wheel matches the measured hardware and keeps CI under the time limit.
  The size and time saved have not yet been measured; the first CI run will record them.

## Consequences

- Contributors must install uv. `docs/environment.md` records the uv version in use.
- Any change to dependencies goes through `pyproject.toml` and updates `uv.lock` in the
  same commit.
- A GPU user who needs CUDA must use a different torch index. This is documented in
  `docs/gpu.md` and needs its own ADR if adopted.
- CI time is checked after the first run. If it exceeds 5 minutes, the slowest step is
  split out of CI and this ADR is revisited.
