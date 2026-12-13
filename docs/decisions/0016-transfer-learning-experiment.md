# 0016. Transfer learning experiment

- Status: Accepted
- Date: 2026-12-13

## Context

The course (Module 3, as recorded in the decision log) asks whether a model pretrained on
common vessel types helps a model for rarer ones. Passenger and high-speed craft (HSC) are
rarer in the DMA data than cargo and tanker vessels. TrAISformer also used only cargo and
tanker vessels (<https://arxiv.org/html/2109.03958v4>). Research note 01 lists the DMA
ship-type values observed in one slice (Cargo, Tanker, Passenger, Fishing, Tug, Pilot,
Other, Undefined and Unknown). **HSC is not among them**, so the HSC group in ADR 0007 must be
built from data we have not yet seen. This is a risk, listed in `docs/research/SUMMARY.md`.

## Options considered

1. **Pretrain on cargo and tanker windows, then fine-tune on passenger and HSC with 10 % of
   their training windows** (chosen). Tests whether the pretrained weights help when data is
   scarce.
2. **Train from scratch on the same 10 %.** Control. Required to read option 1's result,
   because it uses the same data.
3. **Fine-tune on all of their training windows.** Answers a different question: whether
   fine-tuning helps when data is plentiful. Not the course question.
4. **Pretrain on all ship types.** Mixes the target classes into pretraining, so the
   experiment could not show transfer. Rejected.

## Decision

- Pretrain the **Transformer** (ADR 0010) on cargo and tanker training windows.
- Fine-tune on passenger and HSC training windows, using **10 % of them**, selected with a
  fixed seed.
- Control: a Transformer trained from scratch on the same 10 %.
- Compare test error on passenger and HSC, with vessel-cluster bootstrap intervals (ADR 0013).

## Why

- The question is about scarce data, so the fine-tuning set is capped at 10 % and the
  control uses the same windows.
- Pretraining on the same architecture keeps the comparison fair, and the Transformer is the
  model the course asks for.
- Excluding the target classes from pretraining keeps the result honest.

## Consequences

- The passenger and HSC test sets may be small. If the vessel count is too low for a useful
  interval, the report says so rather than drawing a conclusion.
- Vessel-disjoint splits (ADR 0008) apply within each class.
- If HSC is not present as a ship type in the March 2024 data, the experiment is changed
  and this ADR is superseded. That is checked in the data step, before any training.
