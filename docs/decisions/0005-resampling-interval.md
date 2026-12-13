# 0005. Resampling interval

- Status: Accepted
- Date: 2026-12-13

## Context

AIS reports arrive irregularly. Class A reports every 2-10 s underway (research note
01, section 5), and a voyage gap can be up to 10 min under ADR 0004. The targets are
+10, +20 and +30 min (`CLAUDE.md`), and the models use sequence inputs and sequence
targets. Both need a regular grid. The published work uses 10 min (TrAISformer,
<https://arxiv.org/html/2109.03958v4>), 15 min (Capobianco et al., <https://arxiv.org/abs/2101.02486>)
and 2 min (the physics-informed paper, <https://arxiv.org/abs/2506.12029>). Research note 02
(section 7, item 2) recommended 2 min.

## Options considered

1. **10 min.** TrAISformer's step. Gives only 1-3 target steps at +10/+20/+30, too few
   to show the trend in the error. Source: <https://arxiv.org/html/2109.03958v4>
2. **15 min.** Capobianco et al. Too coarse for 10-30 min targets. Source:
   <https://arxiv.org/abs/2101.02486>
3. **2 min.** Recommended by research note 02, with the physics-informed paper as
   precedent. Source: <https://arxiv.org/abs/2506.12029>
4. **1 min.** Exactly 10, 20 and 30 target steps per window, and a per-minute sequence
   target.

## Decision

Resample each voyage to a **1-minute grid** by linear interpolation of positions in a
local metric frame (ADR 0007). COG is interpolated through its sine and cosine. SOG is
interpolated linearly.

## Why

- A 1-minute grid puts the +10, +20 and +30 targets on exact grid points and gives a
  per-minute sequence target for each window.
- Class A reports every 2-10 s, so a 1-minute grid samples each voyage densely. We
  expect the interpolation error underway to be small for that reason, but it is not
  measured yet (see Consequences).
- This is a deliberate departure from research note 02's 2 min recommendation. The
  per-minute grid was chosen so that the horizon targets are exact.

## Consequences

- A 30-minute history is 30 steps and a window has 30 future steps (ADR 0006).
- Interpolation error is not yet measured. The pilot must hold out raw fixes, interpolate
  over the gaps, and report the error. If it is large for gaps near 10 min, the gap
  threshold in ADR 0004 is revisited.
- A 10-minute resample is run as a comparability check against TrAISformer, not as the
  main setting.
