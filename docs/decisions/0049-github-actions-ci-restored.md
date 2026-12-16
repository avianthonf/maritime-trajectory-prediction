# 0049. GitHub Actions CI restored

- Status: Accepted
- Date: 2026-12-16

## Context

ADR 0017 (2026-12-13) recorded that GitHub Actions jobs on this private repository were not
starting because of the account's billing state. Until then, the orchestrator ran the CI
commands locally before each merge.

Runs of the CI workflow (`.github/workflows/ci.yml`) now start again. The recent runs on `main`
and on open pull request branches on 16 Dec 2026 all conclude `success`.

`CLAUDE.md` (section c) requires tests and lint to pass before every merge.

## Options considered

1. **Keep local-only checks (ADR 0017).** Works, but the checks are not run in a clean hosted
   environment.
2. **Restore CI as the merge gate and keep the local commands as a pre-push check** (chosen).
3. **Remove the workflow.** Drops a gate that `CLAUDE.md` requires. Rejected.

## Decision

- Lint and tests run in CI on every push (any branch) and on every pull request.
- The author still runs `make lint` and `make test` locally before pushing.
- ADR 0017 is superseded.

## Why

The workflow was never removed, so restoring it costs nothing. Running the checks in a clean
environment catches problems a local environment can hide.

## Consequences

- The docs that said CI was blocked by billing are updated in the same change (`README.md`,
  `PLAN.md`, `docs/handoff.md`, `docs/research/SUMMARY.md`).
- If billing blocks CI again, the workflow stops starting. Fall back to the local commands in
  ADR 0017 and record a new ADR.
