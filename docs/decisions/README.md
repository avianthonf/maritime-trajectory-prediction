# Architecture and process decisions (ADRs)

Every non-trivial choice in this project gets an Architecture Decision Record (ADR).
An ADR records the context, the options that were considered, the decision, why it was
made, and what follows from it. ADRs are short and are never rewritten to hide an earlier
decision: a changed decision gets a new ADR that marks the old one as "Superseded by NNNN".

## File naming

`docs/decisions/NNNN-short-title.md`, where `NNNN` is the next four-digit number and the
title is lower-case with hyphens. Numbers are never reused.

## Status values

- **Proposed**: written, not yet in force.
- **Accepted**: in force.
- **Superseded by NNNN**: replaced by a later ADR. Keep the file.

## Template

Copy this block into a new file and fill it in:

```markdown
# NNNN. Title

- Status: Proposed
- Date: YYYY-MM-DD

## Context

What situation or constraint forces a choice? Link the measured numbers or documents that
matter, for example `docs/environment.md`.

## Options considered

1. **Option A**: one-line description. Link: <https://...>
2. **Option B**: one-line description. Link: <https://...>
3. **Option C**: one-line description. Link: <https://...>

## Decision

The option chosen, stated in one or two sentences.

## Why

The reasons, tied to the context. Say what was traded away.

## Consequences

What becomes easier, what becomes harder, and what must be checked later.
```

## Index

| Number | Title | Status |
|---|---|---|
| 0001 | [Orchestration and git workflow](0001-orchestration-and-git-workflow.md) | Accepted |
| 0002 | [Python tooling](0002-python-tooling.md) | Accepted |
| 0003 | [Data range and region](0003-data-range-and-region.md) | Accepted |
| 0004 | [Cleaning thresholds](0004-cleaning-thresholds.md) | Accepted |
| 0005 | [Resampling interval](0005-resampling-interval.md) | Accepted |
| 0006 | [Windowing and history](0006-windowing-and-history.md) | Accepted |
| 0007 | [Coordinate frame and features](0007-coordinate-frame-and-features.md) | Accepted |
| 0008 | [Train, validation and test splits](0008-train-val-test-splits.md) | Accepted |
| 0009 | [Baselines](0009-baselines.md) | Accepted |
| 0010 | [Deep models](0010-deep-models.md) | Accepted |
| 0011 | [Loss and probabilistic head](0011-loss-and-probabilistic-head.md) | Accepted |
| 0012 | [Conformal calibration](0012-conformal-calibration.md) | Accepted |
| 0013 | [Metrics and significance](0013-metrics-and-significance.md) | Accepted |
| 0014 | [Libraries](0014-libraries.md) | Accepted |
| 0015 | [Compute plan](0015-compute-plan.md) | Accepted |
| 0016 | [Transfer learning experiment](0016-transfer-learning-experiment.md) | Accepted |
| 0017 | [Local checks while CI is blocked](0017-local-checks-while-ci-blocked.md) | Superseded by 0049 |
| 0018 | [Per-day pipeline and output layout](0018-per-day-pipeline-and-output-layout.md) | Accepted |
| 0019 | [GPU path](0019-gpu-path.md) | Accepted (narrowed by 0032) |
| 0020 | [Select the best checkpoint on validation ADE](0020-select-metric-val-ade.md) | Accepted |
| 0021 | [Robust mean loss for the residual models (Huber, ADE)](0021-robust-mean-loss.md) | Accepted |
| 0022 | [Trainer device key](0022-trainer-device.md) | Accepted |
| 0023 | [Demo app: calibration, model keys and inputs](0023-demo-app-choices.md) | Accepted |
| 0024 | [Transformer training: input standardisation, decoder query start and learning rate](0024-transformer-training.md) | Accepted |
| 0025 | [Ablation study: configs, runner and evaluation](0025-ablation-study.md) | Accepted |
| 0026 | [Vessel-only split mode](0026-vessel-only-split.md) | Accepted |
| 0027 | [Per-window quality flags](0027-quality-flags.md) | Accepted |
| 0028 | [TCN encoder and mixture density head](0028-tcn-and-mixture-head.md) | Accepted |
| 0029 | [Conditional coverage, Mondrian conformal and delayed adaptive conformal](0029-conditional-coverage.md) | Accepted |
| 0030 | [Traffic density: neighbouring vessels around each window anchor](0030-traffic-density.md) | Accepted |
| 0031 | [Evaluation extensions: density, unflagged subset, robust summary, skill against a reference](0031-evaluation-extensions.md) | Accepted |
| 0032 | [Converged training on Modal and the ablation recipe](0032-converged-training-on-modal.md) | Accepted |
| 0033 | [Quickstart on the sample: shared-window fallback and a local quickstart run](0033-quickstart-sample.md) | Accepted |
| 0034 | [Visual views: plotly 3D with a CDN script, matplotlib 3D for the PNG, folium for the animation](0034-visual-views-3d-and-animation.md) | Accepted |
| 0035 | [Past-only CV gate: a hybrid point forecast for the median gap](0035-past-only-cv-gate.md) | Accepted |
| 0036 | [Geometric-median point forecast for the mixture ensemble](0036-geometric-median-point-forecast.md) | Accepted |
| 0037 | [Unbounded ACI regions: keep the method, report the share, average over bounded regions](0037-aci-unbounded-regions.md) | Accepted |
| 0038 | [Conditional coverage for manoeuvring windows: keep the split region and document the limit](0038-conditional-coverage-manoeuvres.md) | Accepted |
| 0039 | [TrAISformer adaptation: tokens, sampling and selection](0039-traisformer-adaptation.md) | Accepted |
| 0040 | [Transfer experiment rerun on the vessel-only split, locally on CPU with three seeds](0040-transfer-on-vessel-only-split.md) | Accepted |
| 0041 | [Distribution-shift test: March-trained models on June 2024](0041-distribution-shift-june.md) | Accepted |
| 0043 | [No voyage stitching across day boundaries](0043-no-voyage-stitching-across-days.md) | Accepted |
| 0044 | [Generated result tables in the report, slides and RESULTS](0044-generated-report-tables.md) | Accepted |
| 0045 | [Split-integrity sensitivity: report three sensitivities, do not rebuild now](0045-split-integrity-sensitivity.md) | Accepted |
| 0046 | [Past-only manoeuvre label for the breakdowns and conditional coverage](0046-past-only-manoeuvre-label.md) | Accepted |
| 0047 | [Raw-fix gap flag as a post-hoc sensitivity; disclose the skew of val_es](0047-gap-flag-and-val-es-skew.md) | Accepted |
| 0048 | [Report PDF under 1 MB: JPEG figures and an untagged Chromium print](0048-report-figure-downscale.md) | Accepted |
| 0049 | [GitHub Actions CI restored](0049-github-actions-ci-restored.md) | Accepted |

Number 0042 is unused. No ADR file was ever committed under that number (`git log --all -- 'docs/decisions/0042*'` is empty), and numbers are never reused.
