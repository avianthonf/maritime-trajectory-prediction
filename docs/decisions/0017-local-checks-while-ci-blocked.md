# 0017. Local checks while CI is blocked

- Status: Superseded by ADR 0049
- Date: 2026-12-13

## Context

The continuous-integration workflow (`.github/workflows/`, decided in ADR 0002, section 5)
runs `uv sync --frozen`, ruff lint, ruff format check and `pytest -m "not slow"` on every
pull request. For this private repository, GitHub Actions jobs are not starting. GitHub
reports: "recent account payments have failed or your spending limit needs to be increased".
Fixing billing is the account owner's action, not ours. `CLAUDE.md` (section c) requires tests
and lint to pass before every merge.

## Options considered

1. **Run the identical commands locally before every merge, and record the result on the
   pull request** (chosen). Keeps the gate, and the workflow stays in place for when billing
   is fixed.
2. **Fix the billing.** The right long-term fix. Outside this project's control, so it is not
   a plan the project can rely on.
3. **Remove the workflow.** Drops a gate that ADR 0002 requires. Rejected.
4. **Merge without checks.** Breaks `CLAUDE.md` section c. Rejected.

## Decision

- Before every merge, the orchestrator runs these commands locally, in the same order as the
  workflow: `uv sync --frozen`, `uv run ruff check .`, `uv run ruff format --check .` and
  `uv run pytest -m "not slow"`. It also runs `uv run pre-commit run --all-files`.
- The pull request records the commands and their results.
- The workflow file is not changed or removed. It runs again once billing is fixed.

## Why

- The commands are the same, so the local result is the gate that the workflow would have
  applied.
- Recording the result on the pull request keeps the review trail that CI would have given.
- Removing or bypassing the gate would make the history less trustworthy than the blocked
  check does.

## Consequences

- A local run is not an independent check of the environment. The first CI run after billing
  is fixed must be compared with the last local run, and any difference is a finding.
- The CI time limit in ADR 0002 (under 5 minutes) cannot be measured until the workflow runs.
- Reviewers must check the recorded command output on each pull request, since there is no
  automated status check.
