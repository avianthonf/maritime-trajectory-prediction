# 0044. Generated result tables in the report, slides and RESULTS

- Status: Accepted
- Date: 2026-12-16

## Context

The headline tables were typed by hand into `reports/report.md`, `reports/slides.md` and
`reports/RESULTS.md`. The audit of `docs/handoff.md` found a stale state section (VES-14). The
seed step that should print the Transformer and TCN seed spread had no code in the repository,
so its SDs had to be typed as well. A hand-typed table can drift from `reports/results/*.csv`
without any check failing.

`scripts/make_results_md.py` rewrites all of `reports/RESULTS.md`. Its sections are generated,
but the hand sections added later (the seed table, the reference values, the median gap,
the point forecast, the ablations) are not, so a rerun drops them.

## Options considered

1. **Hand-typed tables, checked by a reviewer.** No code. Drift is found only by reading.
2. **Generate whole documents.** Would replace the prose around the tables, which is written
   by hand and must stay so.
3. **Marker blocks in the documents, rendered from the CSVs (chosen).** Each table sits between
   `<!-- BEGIN TABLE:<name> -->` and `<!-- END TABLE:<name> -->`. `scripts/make_report_tables.py`
   rewrites only the text between the markers, and `--check` exits non-zero when a block is
   stale. `tests/test_report_tables.py` runs the check in `make test`.

## Decision

Option 3. The generator lives in `scripts/make_report_tables.py`. It renders every table listed in
`RENDERERS` in that script. Those cover the main tables of report section 7.1, the paired
differences of 7.2, the seed table of 7.6, the slide tables and the RESULTS tables. The rendered
format is the format of the hand-typed tables, so a block regenerated from unchanged CSVs is
byte-identical to the text it replaced.

Seed statistics come from `aistraj.eval.seeds.seed_summary`. It groups `<arm>_s<seed>` models
with the parser the ablations use (`group_arms`) and skips names without a seed, so `stay_still`
and `cv` do not break it. The SD is the sample SD (ddof 1) of the per-seed mean and median.

## Why

Generated blocks keep each number tied to a committed CSV, and the drift test fails on the
first stale value. Replacing only the blocks keeps the prose, which carries the interpretation,
under human control. Keeping the rendered format identical makes the first regeneration a
no-op on the numbers: every hand-typed table was checked against the CSVs and matched.

The trade-off is that the generator knows the layout of each table. A new table needs a
renderer, a row in `TARGETS` and a block in the document.

## Consequences

- The drift test runs in `make test`. It reads only the committed CSVs and the three documents.
- `scripts/make_results_md.py` writes every section of `reports/RESULTS.md` between the same
  BEGIN and END markers, using the renderers of `make_report_tables.py`, so `make_results_md`
  followed by `make_report_tables` is the documented sequence and the result passes the check.
  An existing file keeps all text outside its markers, so the hand sections (the median gap, the
  point forecast, the ablations, the source list) survive a rerun. A file without the markers
  is refused rather than rewritten.
- Pure prose, figures and the bullet lists that compare percentages stay hand-written. Only
  tables that are direct readings of the CSVs are generated.
- Editing a generated block by hand is caught by the drift test. Edit the renderer instead.
