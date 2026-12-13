# Escalation log

## Purpose

This log records every time a task was re-run on a more capable model. It shows where the
default setup (Opus orchestrator, Haiku subagents at medium effort) was not enough, and
whether the failure was about capability or about the brief. The log is evidence for the
report and for ADR 0001.

## Rules

These rules come from `CLAUDE.md` section (b):

- Escalate only when a Haiku subagent fails the **same** task **twice** for capability
  reasons. Re-run that task once on `sonnet` at effort `medium`.
- A failure caused by a poor brief is not a capability failure. Fix the brief and re-run on
  Haiku instead of escalating.
- Never escalate to Opus subagents.
- Never escalate because a task is big. Split it.
- Log every escalation here, with: the task, both Haiku failures, why the failure was
  capability and not the brief, and the Sonnet outcome.

## Log

| # | Date | Task | Haiku failure 1 | Haiku failure 2 | Why capability (not brief) | Sonnet outcome |
|---|---|---|---|---|---|---|
| 1 | 2026-12-13 | Make residual GRU match/beat CV on pilot (diagnose + fix) | 4 tuning runs (lr, clip, sigma floor) + init fix; +10 min stayed 337–639 m vs CV 321 m; cause not found | Tested teacher forcing off and input standardisation as briefed; best +10 min 353 m; cause not found | Briefs named concrete checks and hypotheses, all executed correctly; the agent could not find the cause from the evidence (in-sample bias, median ≫ CV), which needs deeper diagnosis | Cause found: heavy-tailed residual, so MSE/NLL fit the tail; Huber loss, no teacher forcing gives 314.6/988/1932 m vs CV 321/1027/1984 (ADR 0021) |
