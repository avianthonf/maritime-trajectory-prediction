# 0009. Baselines

- Status: Accepted
- Date: 2026-12-13

## Context

A deep model is only worth reporting if it beats simple motion models on the same windows
(`CLAUDE.md`, section h: baselines must beat "stay still"). The literature gives several
standard choices: constant velocity and dead reckoning (EnvShip, <https://arxiv.org/abs/2606.15240>),
constant turn rate and velocity (CTRV, Schubert et al. 2008,
<https://www.semanticscholar.org/paper/4c87cf268bef27a01b34eac7566770102c877cfa>), and a
Kalman filter (research note 03, section 3). CTRV's original paper covers road vehicles, so
its vessel parameters are our choice (research note 02, section 4). Our windows and
horizons come from ADRs 0005 and 0006.

## Options considered

1. **Stay still only.** A sanity check, not a real comparison. Used as the floor.
2. **Constant velocity from the last SOG and COG** (chosen). Uses the state AIS reports
   directly. The three-point mean velocity in EnvShip is an alternative (research note 02,
   section 4), not implemented here.
3. **Kalman filter**, constant velocity in local metres. Option A: `filterpy`, an external
   package (research note 03, section 3). Option B: hand-written in numpy (chosen).
4. **CTRV** with turn rate estimated from the last 5 min of unwrapped COG
   (<https://www.semanticscholar.org/paper/4c87cf268bef27a01b34eac7566770102c877cfa>).

## Decision

- **Stay still**: the last observed position at every horizon.
- **Constant velocity (CV)**: from the last SOG and COG.
- **Constant turn rate and velocity (CTRV)**: turn rate is the robust slope of unwrapped
  COG over the last 5 min.
- **Kalman filter**: constant velocity in local metres. Process and measurement noise are
  fitted on the training split by grid search, maximising likelihood. Written by hand in
  numpy. `filterpy` is used only as an optional cross-check in the tests.

## Why

- Stay-still is the minimum any model must beat. CV and CTRV are the motion models a
  reviewer will expect. The Kalman filter is the standard recursive baseline and gives a
  covariance that the uncertainty comparison needs (ADR 0012).
- SOG and COG are the state AIS reports directly, so CV needs no tuning window.
- A hand-written filter is about 50 lines, has no dependency, and is easy to explain in the
  report (research note 03, section 3).

## Consequences

- CV uses the reported SOG and COG, so its error depends on their precision. The report
  says so, and notes that the three-point EnvShip variant was not run.
- CTRV's turn-rate estimate depends on the 5 min window. It is a fixed design choice and
  is not tuned on the test set.
- Kalman noise is fitted on train only. Using validation or test data would be leakage.
- Checks that must hold: each baseline beats stay-still at every horizon, and error grows
  from 10 to 20 to 30 min (`CLAUDE.md`, section h).
