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

No escalations so far.
