---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->

# Vessel trajectory prediction from AIS

## 10 to 30 minutes ahead, with uncertainty

PAAML506, VIT MSc AI/ML, problem P02

avianthonf, 13 December 2026

---

## Why this matters

- Busy waters such as the Kattegat and Øresund need early warning of ship positions.
- Collision avoidance and traffic planning use forecasts 10 to 30 minutes ahead.
- A point forecast alone is not enough: the forecast needs an honest uncertainty region.

---

## The data

- Danish Maritime Authority (DMA) Class A AIS, March 2024.
- Box: lat 55.0 to 58.0 N, lon 10.3 to 13.0 E (Kattegat and Øresund).
- 1,113,614 windows built, 542,065 labelled.
- Split by vessel and by date: test has 37,099 windows from 175 vessels.

Source: `docs/data_card.md`, `reports/RESULTS.md`

---

## The method

- Input: 30 minutes of history, as 30 one-minute steps.
- Target: displacement from a constant-velocity (CV) prediction, in a heading-aligned frame.
- Models: GRU and LSTM seq2seq, and a Transformer.
- Huber loss on the mean; Gaussian head with split conformal regions at 50% and 90%.

---

## The baselines

- **Stay still:** predict the last position.
- **Constant velocity (CV):** extend the last velocity.
- **Constant turn rate (CTRV):** extend the last velocity with a turn rate.
- **Kalman filter:** constant-velocity model with fitted noise terms.

Source: `reports/RESULTS.md`, ADR 0009

---

## Headline: mean error on the test split

Mean haversine error in metres, with 95% vessel-cluster bootstrap CI.

| Model | +10 min | +20 min | +30 min |
|---|---|---|---|
| `stay_still` | 2,648 [2,397, 2,911] | 5,153 [4,643, 5,695] | 7,522 [6,716, 8,381] |
| `cv` | 418 [323, 523] | 1,252 [973, 1,569] | 2,262 [1,812, 2,784] |
| `ctrv` | 519 [409, 643] | 1,562 [1,298, 1,875] | 2,723 [2,354, 3,124] |
| `kalman` | 444 [345, 556] | 1,289 [1,005, 1,612] | 2,305 [1,853, 2,836] |
| `gru` | 350 [283, 421] | 932 [800, 1,067] | 1,602 [1,425, 1,781] |
| `lstm` | 345 [283, 411] | 931 [799, 1,065] | 1,589 [1,412, 1,766] |
| `transformer` | 354 [288, 422] | 946 [818, 1,081] | 1,615 [1,441, 1,803] |

Source: `reports/RESULTS.md`

---

## Error grows with the horizon

![w:880](figures/error_vs_horizon.png)

Paired difference from CV at +30 min (negative is better): GRU -660 m [-1,127, -283]; LSTM -673 m [-1,151, -289]; Transformer -646 m [-1,097, -269].

---

## Uncertainty: 90% coverage

![w:820](figures/coverage_vs_nominal.png)

- Deep models: 88.7% to 90.6% coverage at 90%. CV: 84.0% to 86.0%.
- Cause: calibration days (19 to 22 March) had smaller CV errors than test days (283 m vs 418 m at +10 min).

Source: `reports/RESULTS.md`, `reports/figures/README.md`

---

## Case study: a turn

![w:760](figures/case_turn.png)

Window 13177 is picked by rule: a course change of 45 to 120 degrees at 8 kn or more. Best-model (LSTM) error at +30 min: 2,948 m.

148 of 37,099 test windows (0.40%) report speed under 1 kn while the track moved; they stay in the results.

Source: `reports/figures/README.md`, `README.md` (Limitations)

---

## What the Transformer attends to

![w:820](figures/attention_map.png)

On average attention is near-uniform across the history. In the turn case, late forecast steps focus on the last 4 to 6 minutes.

---

## Ablations and transfer

Ablations at +30 min, reduced scale (100k windows, 3 epochs), mean error m [95% CI]:

| Arm | +30 min |
|---|---|
| `reference` (full 30-min history) | 1,822 [1,577, 2,086] |
| `reference_mc20` (MC dropout, 20 samples) | 1,823 [1,579, 2,087] |
| `history10` / `history20` | 1,881 [1,625, 2,180] / 1,844 [1,593, 2,120] |
| `nostatic` (no static vessel features) | 1,918 [1,624, 2,238] |
| `loss_mse` / `loss_nll` / `loss_beta_nll` | 1,875 [1,656, 2,109] / 2,221 [1,805, 2,696] / 2,049 [1,755, 2,392] |
| `cell_lstm` / `ensemble3` | 1,814 [1,574, 2,070] / 1,837 [1,586, 2,110] |

Transfer at +30 min (8 test vessels): fine-tune 2,886 m vs scratch 3,231 m vs CV 4,515 m.

Source: `reports/results/ablations/RESULTS.md`, `reports/results/transfer/RESULTS.md`

---

## Limitations and next steps

- Limits: CPU-only, short training (5 epochs GRU/LSTM, 4 Transformer); one region, one month; coverage shifts between days.
- Next: a GPU run (`docs/gpu.md`) for longer training and full-scale ablations.
- Syllabus: Modules 2 to 4 are covered; see `README.md`, "Syllabus mapping".
