# Handoff: phase 2 (audit fixes and GPU training on Modal)

Read this first if you are a new session picking up the project. Then read `CLAUDE.md`,
`PLAN.md` and the audit list below. Keep this file current: update the state table whenever a
pull request merges.

## Why phase 2 exists

Phase 1 (PRs #1 to #34) delivered every item of the original prompt in some form. An audit on
2026-12-13 found it below an expert standard. These were the main problems:

- The GRU, LSTM and Transformer were stopped after 4 to 5 of their 30 epochs by a 60-minute
  CPU cap, so the cosine schedule never reached low learning rates.
- Constant velocity (CV) beats the deep models at the median. At +10 min CV is 96 m and the
  GRU 109 m (v5, `reports/results/summary.csv`; the audit measured 101 m and 114 m on the
  earlier build). On straight segments, which are 66% of test windows (104,548 of 157,924), the
  CV has the lower median at every horizon for the ensemble's mean forecast at the audit
  (`reports/results/breakdown_manoeuvre.csv`). The ADR 0036 point forecast differs; see the state table.
- The vessel-and-date split left 51% of the windows unused, with 175 test vessels and 78
  calibration vessels. The vessel-only build has 417 test vessels and 237 calibration vessels
  (`reports/results/meta.json`).
- Several items are missing: the traffic-density breakdown, harbour and crossing cases,
  conditional coverage, a committed interactive map, a 3D view, and a passing CI run.

The audit is a Claude Doc at https://claude.ai/artifact/Lm3PKzimKa1TPKK4fWXswa, with a ranked
punch list of 16 items. The owner asked for all of it to be finished end to end, with GPU
training on Modal.

## Modal: access and budget (hard rules)

- Credentials are the environment variables `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, set in
  this Claude Code environment's settings. They are visible only to sessions started after
  they were added. Check that they are set without printing their values:
  `for v in MODAL_TOKEN_ID MODAL_TOKEN_SECRET; do [ -n "${!v}" ] && echo "$v set"; done`.
  If they are not set, stop the Modal work and say so. Do not work around it.
- Install the client with `uv add --dev modal` (version 1.7.0 was current on 2026-12-14), then
  confirm auth with a tiny function, for example one that returns `torch.cuda.is_available()`
  on a T4 with a 2-minute timeout.
- The account has $30 of free credit in total. Hard cap: $25 for the whole project, with $5
  kept in reserve. Never add a card or change billing. If finishing would need more than the
  cap, stop at a clean point and report what is left and its estimated cost. The owner will
  switch to another Modal account only if asked.
- Before every run, estimate its cost as GPU price per hour times the function timeout and
  write the estimate in `docs/modal_costs.md`. After the run, write the actual cost from the
  Modal dashboard or CLI, and the running total against the cap.
- Use the cheapest GPU that does the job: T4 or L4 first, A10G only if clearly worth it.
  Set a timeout on every function. Use early stopping. Checkpoint to a Modal Volume so that a
  timeout never wastes a run. Debug on CPU, or with tiny smoke runs, before any full GPU run.
  Leave no idle or long-lived containers.
- Upload the processed dataset to a Modal Volume once, then reuse it. Never put data,
  checkpoints or logs in git.

## State (update as PRs merge)

Current state (16 Dec 2026): every audit item in the table below is done, and every Linear issue under VES-2 is closed. The Modal ledger is at $20.45 of the $25 cap (`docs/modal_costs.md`).

| Item | State | Where |
| --- | --- | --- |
| DMA terms of use | Done: the pages could not be opened, the URLs tried are logged, licence still unverified | #34 |
| Vessel-only split and quality flags, ADRs 0026 and 0027, dataset rebuild | Done | #38 |
| TCN encoder and mixture density head, ADR 0028 | Done | #37 |
| Per-group coverage, Mondrian and adaptive conformal, ADR 0029 | Done | #40 |
| Traffic-density feature and breakdown | Done | #39, #41 |
| Runnable from a fresh clone and a passing CI run | Fresh clone done (ADR 0033). CI passes locally; GitHub Actions is blocked by account billing | #43, #44 |
| Modal training script, volume and cost ledger | Done: $20.45 of the $25 cap | #36, #47, #49, #72 |
| Train GRU, LSTM, Transformer, TCN and GRU+MDN to convergence, LR sweep, 3 seeds | Done: 15 runs, weights on the `aistraj-data` volume | #42, #47 |
| Median gap against CV: analysis and fixes | Done: deep models win on manoeuvres and high density, CV keeps the median on straight runs; a past-only gate does not close it (ADR 0035) | #50, #51 |
| Proper ablations: converged recipe, 3 seeds, paired differences | Done | #48 |
| Re-evaluate everything: density, ship type, speed, manoeuvre, conditional coverage, with and without flagged windows | Done (v5) | #49, #50 |
| Visuals: skill-vs-CV figure, harbour and crossing cases, interactive map, 3D view, error maps | Done | #46, #50 |
| Reuse and literature | Done: crepes and filterpy cross-checks, phase-2 note | #45, #47 |
| TrAISformer adaptation, one seed, ADR 0039 (`reports/results/traisformer/`) | Done: mean below CV at every horizon, median above CV at every horizon | #71 |
| Transfer rerun on the vessel-only split, three seeds, ADR 0040 (`reports/results/transfer_v/`) | Done: no benefit over scratch at +30 min (2,570 against 2,576 m); coverage sanity check fails | #65 |
| Later-month test (VES-4): March-trained models on June 2024, March calibration, unseen-vessel subset (ADR 0041, `reports/results/shift/`) | Done: no June-minus-March change CI excludes zero; ensemble 90 % coverage within 1 point of nominal | #78 |
| Report, PDF, slides, README and RESULTS with the new numbers | Done | #52, #53, #54 |

## Order of work
This was the plan at the start of phase 2. Its steps are done; the state table above is the current status.


1. Merge the three open branches above. Rebuild data with the vessel-only split.
2. Add the density feature. Upload the dataset to a Modal Volume. Write `scripts/modal_train.py`,
   which runs the existing `scripts/train.py` logic remotely with resume from the volume.
3. Run smoke tests on a T4 (a few minutes each). Then run a short LR sweep on the GRU at
   reduced scale.
4. Train the main models to convergence. Then train seeds 1 and 2 for the best two models if
   the budget allows.
5. Run the evaluation on CPU here (it takes about 30 min per run). Then the median-gap
   analysis, ablations, visuals, and finally the deliverables.

## Rules carried over

The orchestrator plans, briefs subagents (Haiku, effort medium), reviews diffs and merges. Make
one logical change per commit, and put an ADR behind every non-trivial choice. Run tests and
lint before every merge. Start long jobs with nohup and a log file, and poll the log yourself:
no subagent may end while its own job runs, and none may resend its report.
