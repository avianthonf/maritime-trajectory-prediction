# CLAUDE.md

Operating rules for Claude sessions working in this repository. Read this first.

**Phase 2 is done.** Open work is tracked in Linear (parent VES-2). Read `docs/handoff.md`
next: it holds the current state and the Modal budget rules.

## (a) Project

Vessel trajectory prediction from AIS data (Danish Maritime Authority, DMA). The project
predicts ship positions 10, 20 and 30 minutes ahead in busy waters, with calibrated
uncertainty bounds. It uses deep sequence models (LSTM/GRU seq2seq, Transformer) and
compares them against strong simple baselines (constant velocity, constant turn rate,
Kalman filter). It is a Deep Learning course project (PAAML506, VIT MSc AI/ML, problem P02).

## (b) Operating model

The main session (Opus) is the **orchestrator only**. It:

- plans the work and keeps `PLAN.md` current;
- writes standalone briefs for subagents;
- splits work into independent units;
- reviews subagent diffs against their briefs;
- runs the final checks and merges pull requests;
- writes no more than about 20 lines of code itself.

All hands-on work goes to subagents: research, code, tests, running scripts, plots and
docs. Subagents run on model `haiku` with effort `medium`. Their definitions live in
`.claude/agents/`: `researcher`, `data-engineer`, `modeler`, `evaluator`, `visualizer`,
`writer`, `reviewer`.

**Escalation.** Re-run a task on `sonnet` (effort `medium`) only when a Haiku subagent
fails the **same** task twice for capability reasons, not because the brief was bad. The
escalation is logged in `docs/escalations.md` with the task, both failures, and why the
failure was capability rather than brief. Never escalate to Opus subagents. Never
escalate because a task is big: split it instead.

**Briefs.** Every brief is standalone. It states the goal, the inputs, the exact output
path, an acceptance test, the constraints, and this report-back line: "report back: what
you did, what you verified by running it, what you could not verify".

**Parallelism.** Independent subagents run in parallel. Never run two subagents on the same
file at once. Use separate files, or separate git worktrees and branches.

**No questions to the user.** Never stop to ask the user. Pick the most defensible default
and record it as an ADR (see (d)).

## (c) Clean diffs and commits (hard rules)

- One logical change per commit.
- No unrelated edits and no drive-by refactors.
- Formatting-only changes go in their own commit.
- Never commit: data (except the tiny `data/sample/`), checkpoints, logs, notebook outputs,
  caches, secrets, or figures larger than 1 MB. Small PNG or SVG files under 1 MB may go in
  `reports/figures/`.
- Conventional commit types: `feat`, `fix`, `test`, `docs`, `chore`, `refactor`.
- Every commit body explains **why**, not only what.
- Short-lived feature branches go to a pull request into `main`. The PR description states
  what changed, why, how it was verified, and the key plots.
- The orchestrator reviews the diff against the brief, then merges.
- Tests and lint must pass before every merge.

## (d) Decision log rule

Every non-trivial choice gets an ADR in `docs/decisions/NNNN-title.md`. Each ADR has
context, the options considered (with links), the decision, why, and consequences. Each
ADR is indexed in `docs/decisions/README.md`. Use the template in that README.

## (e) How to run

```bash
uv sync                                   # install the locked environment
make lint                                 # ruff lint and format check
make test                                 # = uv run pytest -m "not slow"
uv run pre-commit run --all-files         # all pre-commit hooks
```

Run the tests and lint before every commit that touches code, and before every merge.

## (f) Project layout

- `src/aistraj/`: the package, with subpackages `data/`, `models/`, `eval/`, `train/`, `viz/`, and top-level modules `__init__.py`, `config.py`, `geo.py`.
- `scripts/`: entry points that call the package.
- `configs/`: YAML experiment configs.
- `tests/`: pytest tests. Slow tests are marked `slow`.
- `data/raw`, `data/interim`, `data/processed`: git-ignored.
- `data/sample/`: a tiny committed sample used by tests and CI.
- `docs/`: `environment.md`, `handoff.md`, `modal_costs.md`, `research/`, `decisions/`, `eda/`, `data_card.md`, `gpu.md`, `escalations.md`.
- `reports/`: `report.md`, `RESULTS.md`, `results/*.csv`, `figures/`, `maps/`, `slides.md`.
- `app/`: the demo application.
- `.claude/agents/`: the subagent definitions.

## (g) Compute

The compute is CPU-only here. The measured numbers and the sizing budgets are in
`docs/environment.md`; read it before planning any data or training step. Rules:

- Work must be resumable. Checkpoints and caches are keyed by a hash of their config.
- The container is ephemeral. Commit and push before leaving a session.
- The GPU path is documented in `docs/gpu.md`. Never use a paid service (Kaggle paid tier,
  Modal, cloud GPUs and similar) without the user's explicit approval.

## (h) Sanity checks that must hold

- Baselines beat "stay still" (predict the last position).
- Error grows with the horizon (10 min < 20 min < 30 min).
- Conformal coverage on the test set is within a few points of the nominal level.
- No vessel appears in both train and test (split by vessel, not by window).
- If results look too good, investigate leakage before believing them.
