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
| Research note: dataset (DMA AIS, format, licence, sizes) | researcher | done | #5 |
| Research note: prior work on vessel trajectory prediction | researcher | done | #5 |
| Research note: reusable code | researcher | done | #5 |
| Research note: uncertainty methods (NLL head, conformal, MC dropout, ensembles) | researcher | done | #5 |
| Research note: visualisation | researcher | done | #5 |
| SUMMARY.md (synthesis of the five notes, decisions to take) | orchestrator | done | #5 |

## Phase 2: Data pipeline

| Task | Owner | Status | PR |
|---|---|---|---|
| Scripted resumable download with checksums | data-engineer | done | #6 |
| Cleaning (invalid positions, speeds, duplicates) | data-engineer | done | #4 |
| Voyage splitting | data-engineer | done | #4 |
| Resampling | data-engineer | done | #4 |
| Windowing (history and 30-minute target horizon) | data-engineer | done | #3 |
| Local metric frame features | data-engineer | done | #3 |
| Vessel and time split (no vessel in both train and test) | data-engineer | done | #3 |
| Processed tensors (chunked, cached by config hash) | data-engineer | done (main build: 1,113,614 windows, 542,065 labelled, 277 s) | #11 |
| Data card (`docs/data_card.md`) | writer | done | #16 |
| Unit tests on `data/sample/` | data-engineer | done (381 tests pass) | #4, #6, #11 |

## Phase 3: Models

| Task | Owner | Status | PR |
|---|---|---|---|
| Constant velocity baseline | modeler | done | #7 |
| Constant turn rate baseline | modeler | done | #7 |
| Kalman filter baseline | modeler | done | #7 |
| GRU and LSTM seq2seq | modeler | done (main training: 5 epochs) | #9 |
| Transformer | modeler | done (main training: 4 epochs; training fix in ADR 0024) | #9, #21 |
| Probabilistic head (bivariate Gaussian NLL) with split conformal calibration | modeler | done | #8, #10 |
| Optional: MC dropout or ensemble | modeler | done (MC dropout 20 samples and a 3-seed ensemble, evaluated as ablations) | #22, #28 |
| Shared train and eval framework driven by YAML configs | modeler | done | #10 |

## Phase 4: Evaluation

| Task | Owner | Status | PR |
|---|---|---|---|
| Metrics per horizon (10, 20, 30 minutes) | evaluator | done (main test evaluation of 7 models in `reports/RESULTS.md`; ablation and transfer tables in `reports/results/*/RESULTS.md`) | #8, #14, #24, #28 |
| Breakdowns (traffic density, vessel type, manoeuvre) | evaluator | done (ship group, speed band, manoeuvre and traffic-density breakdowns; density in `reports/results/breakdown_density.csv`, ADR 0030) | #24, #39, #41 |
| Bootstrap confidence intervals (over vessels) | evaluator | done | #8 |
| Ablations: history length | evaluator | done (tooling in #22; converged 3-seed results in `reports/results/ablations_v2/`; the earlier window-split run is in `reports/results/superseded/ablations/RESULTS.md`) | #22, #28, #48 |
| Ablations: static features | evaluator | done (tooling in #22; converged 3-seed results in `reports/results/ablations_v2/`; the earlier window-split run is in `reports/results/superseded/ablations/RESULTS.md`) | #22, #28, #48 |
| Ablations: loss | evaluator | done (tooling in #22; converged 3-seed results in `reports/results/ablations_v2/`; the earlier window-split run is in `reports/results/superseded/ablations/RESULTS.md`) | #22, #28, #48 |
| Ablations: uncertainty method | evaluator | done (tooling in #22; test results in `reports/results/superseded/ablations/RESULTS.md`) | #22, #28 |
| RESULTS.md generator (from results CSVs) | evaluator | done (final `reports/RESULTS.md` from the main evaluation; ablation and transfer `RESULTS.md` files in #28) | #14, #24, #28 |

## Phase 5: Visualisations

| Task | Owner | Status | PR |
|---|---|---|---|
| Interactive folium map (tracks and uncertainty bounds) | visualizer | done in code (`viz/maps.py`, used by the demo app); the generated case map is 1.18 MB, so it is not committed | #13, #20 |
| Animated GIF of a voyage (under 1 MB) | visualizer | done (`reports/figures/case_voyage.gif`, about 296 KB) | #23, #25 |
| Static figures (colour-blind-safe matplotlib) | visualizer | done (report figures, including the Transformer and the attention map) | #13, #23, #25 |
| Streamlit demo app (`app/`, runs on sample data) | visualizer | done (ADR 0023) | #20 |

## Phase 6: Report and presentation

| Task | Owner | Status | PR |
|---|---|---|---|
| report.md and PDF (pandoc) | writer | done (`reports/report.md`; `reports/report.pdf` built with pandoc) | #30 |
| README | writer | done (links the report, PDF, slides and result tables) | #27 |
| Marp slides (`reports/slides.md`) | writer | done | #29 |

## Compute

| Task | Owner | Status | PR |
|---|---|---|---|
| `docs/gpu.md`: GPU path, trigger at about 2 hours CPU wall-clock | writer | done | #12 |
| Kaggle and Modal run scripts (`scripts/gpu/`); Lightning AI is a guide only in `docs/gpu.md`, no script (no paid service without user approval) | modeler | done | #12 |
| Training-speed benchmark (per-epoch time, sets the run cut under ADR 0015) | modeler | done (GRU 0.99, LSTM 0.95, Transformer 1.32 ms per window on 2 threads) | #30 |
| Trainer `device` key for GPU runs (see the trainer change in `docs/gpu.md`) | modeler | done | #17, #18 |

## Phase 2: Audit follow-up (see `docs/handoff.md`)

| Task | Owner | Status | PR |
|---|---|---|---|
| DMA terms-of-use search (licence still unverified; URLs tried are logged) | researcher | done | #34 |
| Vessel-only split and per-window quality flags (ADRs 0026, 0027), dataset rebuild | data-engineer | done | #38 |
| TCN encoder and mixture density head (ADR 0028) | modeler | done | #37 |
| Conditional coverage, Mondrian and adaptive conformal (ADR 0029) | evaluator | done | #40 |
| Traffic-density feature and breakdown (ADR 0030) | data-engineer | done | #39, #41 |
| Modal runner, volume and cost ledger (`docs/modal_costs.md`) | modeler | done ($20.45 of the $25 cap, after TrAISformer) | #36, #47, #49, #72 |
| Converged training: GRU, LSTM, Transformer, TCN, GRU+MDN, LR sweep, 3 seeds each (ADR 0032) | modeler | done (15 runs, all plateaued) | #42, #47 |
| Converged ablations as paired, seed-averaged differences | evaluator | done | #48 |
| Re-evaluation v5: density, ship type, speed, manoeuvre, coverage, with and without flagged windows, seed spread, ensemble | evaluator | done | #49, #50 |
| Median gap against CV: analysis and a past-only gate (ADR 0035) | evaluator | done (negative result: the gate never fires usefully) | #51 |
| Visuals: skill-vs-CV figure, harbour and crossing cases, interactive map, 3D view, trips animation (ADR 0034) | visualizer | done | #46, #50 |
| Fresh-clone quickstart on the sample (ADR 0033) | data-engineer | done (checked at the #51 merge: sync, quickstart, lint, 641 tests, app health) | #43, #44 |
| Literature and reuse: crepes and filterpy cross-checks, phase-2 literature note | researcher | done | #45, #47 |
| Report, PDF, slides, README, RESULTS, data card with the v5 numbers | writer | done | #52, #53, #54 |
| TrAISformer adaptation, one seed (ADR 0039, `reports/results/traisformer/`) | modeler | done: mean below CV at every horizon, median above CV at every horizon | #71 |
| Transfer rerun on the vessel-only split, three seeds (ADR 0040, `reports/results/transfer_v/`) | modeler | done: no benefit over scratch at +30 min (2,570 against 2,576 m); coverage sanity check fails | #65 |
| Later-month test (VES-4) | evaluator | in progress | |

GitHub Actions still does not start on this repository because of the account's billing state
(ADR 0017). Lint and tests run locally before every merge.
