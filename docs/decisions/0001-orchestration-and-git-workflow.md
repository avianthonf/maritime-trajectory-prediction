# 0001. Orchestration and git workflow

- Status: Accepted
- Date: 2026-12-13

## Context

The course project (PAAML506, problem P02, vessel trajectory prediction from DMA AIS data)
is built by an AI coding setup rather than by one person typing code. The work covers
research, data engineering, modelling, evaluation, plots, an app and a report. A single
long session that does all of it drifts: context fills up, diffs mix unrelated changes,
and nobody can say which claim was verified. The team needs a way to split the work, keep
each change small enough to review, and keep the cost of each step low.

The main session runs on Opus. Subagents can run on Haiku, Sonnet or Opus, at different
cost and speed. Each subagent starts with a fresh context, so each brief must be
standalone.

## Options considered

1. **Single agent does everything.** One long session writes code, runs tests, writes the
   report and reviews itself. Simple to start. Context grows without bound, reviews are
   self-review, and nothing forces a verified claim.
2. **Orchestrator (Opus) plus Haiku subagents.** The orchestrator plans, writes briefs,
   reviews diffs and merges. All hands-on work goes to Haiku subagents at medium effort,
   with role definitions in `.claude/agents/`. Lowest cost per step. Risk: Haiku fails on
   harder tasks.
3. **Orchestrator (Opus) plus Sonnet subagents.** Same shape as option 2, with Sonnet for
   the hands-on work. Fewer capability failures, higher cost per step, and more time per
   step.

The git workflow was chosen separately:

- **A.** Commits straight to `main`. No review step.
- **B.** Short-lived feature branches, pull request into `main`, orchestrator reviews the
  diff against the brief, then merges. Tests and lint must pass before merge.

## Decision

- Use **option 2**: orchestrator on Opus, all hands-on work on Haiku at medium effort.
- Escalate to **Sonnet (medium)** only when a Haiku subagent fails the same task twice for
  capability reasons. Log each escalation in `docs/escalations.md`. Never escalate to Opus
  subagents, and never escalate because a task is large (split it instead).
- Use **option B** for git: feature branches, pull request into `main`, each reviewed
  against its brief, then merged. Clean-diff rules are in `CLAUDE.md` section (c).

## Why

- Haiku is the cheapest and fastest option, and most of the work (writing a loader, a
  plot, a README section, running a test) is well inside what it does reliably when the
  brief is precise. The orchestrator's job is to make the brief precise.
- Escalation is kept narrow and logged. A failure that is caused by a poor brief is fixed
  by rewriting the brief, so Sonnet is not used to paper over bad briefs. Two failures on
  the same task is a signal that the task is at the edge of capability, not that the
  brief was unclear.
- Opus is kept for planning and review, where judgement matters most and the volume is low.
- Reviewing each merge against its brief makes the orchestrator the single point that
  decides what enters `main`, and the diff is small enough to read.
- Option 1 was rejected because self-review does not catch the errors that matter for a
  forecasting project, such as leakage between vessels in train and test.
- Option 3 was rejected for cost and speed. It may be used later under the escalation rule.

## Consequences

- Every brief must be standalone and must name its acceptance test and its report-back
  format. The orchestrator spends more time writing briefs.
- Subagents may fail. Each failure is recorded, and a second failure on the same task is
  the only trigger for Sonnet.
- Parallel subagents must not edit the same file. Work is split by file or by git worktree.
- `main` only changes through reviewed pull requests, so the commit history is readable
  and each commit has a body that explains why.
- The escalation log becomes evidence for the report: it shows where the Haiku setup was
  and was not enough.
