# PLAN

Project: vessel trajectory prediction from AIS data (DMA), 10/20/30-minute horizons,
calibrated uncertainty, deep sequence models against simple baselines. Course PAAML506,
problem P02.

Status values: `todo`, `in progress`, `done`. The PR column holds the pull request number
once one is open. The orchestrator keeps this file current at each merge.

Owners are subagent roles from `.claude/agents/`. `orchestrator` means the main session.

## Phase 0: Setup

| Task | Owner | Status | PR |
|---|---|---|---|
| environment.md (measured compute, sizing budgets) | writer | done | #2 |
| CLAUDE.md (operating rules) | writer | done | #2 |
| Agent definitions (`.claude/agents/`, model haiku) | writer | done | #2 |
| Python scaffold: uv, ruff, pytest, pre-commit | data-engineer | done | #1 |
| CI on tiny sample (GitHub Actions, under 5 min) | data-engineer | done | #1 |
| ADR folder: README, template, ADR 0001-0002 | writer | done | #2 |
| PLAN.md | writer | done | #2 |

Note: CI runs locally until GitHub billing is fixed (ADR 0017). GitHub Actions jobs on this
private repository are not starting, so the orchestrator runs the same commands
(`uv sync --frozen`, ruff check, ruff format check, `pytest -m "not slow"`) before every merge
and records the result on the pull request. The workflow stays in place.

## Phase 1: Research

| Task | Owner | Status | PR |
|---|---|---|---|
| Research note: dataset (DMA AIS, format, licence, sizes) | researcher | done | — |
| Research note: prior work on vessel trajectory prediction | researcher | done | — |
| Research note: reusable code | researcher | done | — |
| Research note: uncertainty methods (NLL head, conformal, MC dropout, ensembles) | researcher | done | — |
| Research note: visualisation | researcher | done | — |
| SUMMARY.md (synthesis of the five notes, decisions to take) | orchestrator | in progress (this PR) | — |

## Phase 2: Data pipeline

| Task | Owner | Status | PR |
|---|---|---|---|
| Scripted resumable download with checksums | data-engineer | in progress | — |
| Cleaning (invalid positions, speeds, duplicates) | data-engineer | in progress | — |
| Voyage splitting | data-engineer | in progress | — |
| Resampling | data-engineer | in progress | — |
| Windowing (history and 30-minute target horizon) | data-engineer | in progress | — |
| Local metric frame features | data-engineer | in progress | — |
| Vessel and time split (no vessel in both train and test) | data-engineer | in progress | — |
| Processed tensors (chunked, cached by config hash) | data-engineer | todo | — |
| Data card (`docs/data_card.md`) | writer | todo | — |
| Unit tests on `data/sample/` | data-engineer | todo | — |

## Phase 3: Models

| Task | Owner | Status | PR |
|---|---|---|---|
| Constant velocity baseline | modeler | todo | — |
| Constant turn rate baseline | modeler | todo | — |
| Kalman filter baseline | modeler | todo | — |
| GRU and LSTM seq2seq | modeler | todo | — |
| Transformer | modeler | todo | — |
| Probabilistic head (bivariate Gaussian NLL) with split conformal calibration | modeler | todo | — |
| Optional: MC dropout or ensemble | modeler | todo | — |
| Shared train and eval framework driven by YAML configs | modeler | todo | — |

## Phase 4: Evaluation

| Task | Owner | Status | PR |
|---|---|---|---|
| Metrics per horizon (10, 20, 30 minutes) | evaluator | todo | — |
| Breakdowns (traffic density, vessel type, manoeuvre) | evaluator | todo | — |
| Bootstrap confidence intervals (over vessels) | evaluator | todo | — |
| Ablations: history length | evaluator | todo | — |
| Ablations: static features | evaluator | todo | — |
| Ablations: loss | evaluator | todo | — |
| Ablations: uncertainty method | evaluator | todo | — |
| RESULTS.md generator (from results CSVs) | evaluator | todo | — |

## Phase 5: Visualisations

| Task | Owner | Status | PR |
|---|---|---|---|
| Interactive folium map (tracks and uncertainty bounds) | visualizer | todo | — |
| Animated GIF of a voyage (under 1 MB) | visualizer | todo | — |
| Static figures (colour-blind-safe matplotlib) | visualizer | todo | — |
| Streamlit demo app (`app/`, runs on sample data) | visualizer | todo | — |

## Phase 6: Report and presentation

| Task | Owner | Status | PR |
|---|---|---|---|
| report.md and PDF (pandoc) | writer | todo | — |
| README | writer | todo | — |
| Marp slides (`reports/slides.md`) | writer | todo | — |

## Compute

| Task | Owner | Status | PR |
|---|---|---|---|
| `docs/gpu.md`: GPU path, trigger at about 2 hours CPU wall-clock | writer | done | PR (this branch) |
| Kaggle, Modal and Lightning run scripts (no paid service without user approval) | modeler | done | PR (this branch) |
