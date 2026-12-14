# 0027. Per-window quality flags

- Status: Accepted
- Date: 2026-12-14

## Context

Cleaning (ADR 0004) drops fixes that imply more than 40 kn from the last kept fix. The
windows are then built on the resampled, cleaned grid (ADR 0005, ADR 0006). Two kinds of
bad window still get through:

- a step on the resampled grid that implies a high speed, for example after interpolation
  across a gap, or a jump that the cleaning rule kept because it agreed with the next fix;
- a window whose reported speed over ground (SOG) disagrees with the positions. A vessel
  that reports 25 kn while its positions move at 10 kn has either a bad SOG field or bad
  positions. Either way the window is a poor example of motion.

The audit asks for these windows to be marked, not removed. ADR 0026 stopped the discard of
half the windows for the same reason: a discard decides for every later user, and the
evaluation should be able to report results with and without the flagged windows. So each
split file gets per-window flags, and the window counts do not change.

## Options considered

1. **Drop flagged windows in the build.** Simple, but it changes the window counts and the
   labels, and it cannot be undone without a rebuild. This is the kind of discard ADR 0026
   removed. Rejected.
2. **Flag per fix in the cleaning step.** Finer, but the windows are what the models and
   the evaluation see, and a fix flag does not say which windows use it. Rejected for now.
3. **Flag per window, three arrays** (chosen): `flag_jump`, `flag_speed_mismatch` and
   `flagged` (their OR). The evaluation picks the subset it needs.
4. **Speed mismatch on the mean instead of the median.** One bad SOG value in a 30-point
   history would move the mean and flag a clean window. Rejected in favour of the median.
5. **Speed mismatch threshold.** Candidates were 5, 10 and 15 kn. 5 kn is so tight that
   normal course changes and SOG reporting noise would flag clean windows. 15 kn lets
   through most of the 25 kn case above. 10 kn is the middle value and is a config field,
   so it can change without a code change. The value is a choice, to be checked on the
   full build (see Consequences). Context for the thresholds: ADR 0004 (cleaning limits).

## Decision

For each window, with H history points (the last is t0) and Hz target points:

- `flag_jump` is true if any step of the H + Hz - 1 steps implies a speed above
  `clean.implied_speed_max_kn` (40 kn). The step speed is the great-circle distance over
  `interval_s`.
- `flag_speed_mismatch` is true if the median over the history of
  |SOG - implied speed| is above `windows.speed_mismatch_kn` (10 kn). The implied speed of a
  history point is that of the step ending at it. The target has no SOG in the window
  arrays, so the history only is used.
- `flagged` is `flag_jump or flag_speed_mismatch`.

Flags are stored in every split `.npz`. A missing flag in an old archive means False.

## Why

- Marking keeps every window, so the labels and counts of ADR 0026 are unchanged, and the
  evaluation can report with and without flagged windows.
- The median is robust to a short burst of bad SOG, and the 40 kn limit is the one the
  cleaning already uses, so the two steps agree.
- `speed_mismatch_kn` is in the config, and it joins the config hash only when it is not
  its default, so the main build's hash (`b8df54efb1b3`) is kept.

## Consequences

- Cleaning already enforces the 40 kn limit on the fixes, so `flag_jump` should be rare.
  Its main job is to catch steps created by resampling. On the committed sample no window
  is flagged (12 windows).
- Old data: an existing split `.npz` loads with all flags False, which is correct only if
  that build was made before the flags existed. A day cache without flags is rebuilt, so
  a new build always has them.
- The evaluation must say which windows are flagged. Reports should show the main result
  and the result on the unflagged subset.
- The 10 kn threshold is a choice, not a measurement. Once the full build exists, the
  fraction of flagged windows per threshold should be reported, and the threshold changed
  by a new ADR if it flags too many or too few windows.
