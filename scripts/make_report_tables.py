"""Render the headline result tables from reports/results/*.csv into the documents (VES-14).

Each table sits between two HTML comments in the Markdown file::

    <!-- BEGIN TABLE:<name> -->
    | ... generated table ... |
    <!-- END TABLE:<name> -->

Only the text between the markers is replaced. Headings, prose and the figures around the
tables are written by hand. ``tests/test_report_tables.py`` fails when a committed block no
longer matches the CSVs, so a changed result cannot leave an old number in the report.

Usage::

    uv run python scripts/make_report_tables.py          # rewrite the blocks in place
    uv run python scripts/make_report_tables.py --check  # exit 1 if any block is stale

See docs/decisions/0044-generated-report-tables.md.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from aistraj.eval.seeds import seed_summary

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
HORIZONS = (10, 20, 30)

# Display names used in the report's main tables. The `key` is the model name in the CSVs.
MAIN_MODELS = [
    ("stay_still", "Stay still"),
    ("cv", "CV"),
    ("ctrv", "CTRV"),
    ("kalman", "Kalman"),
    ("gru", "GRU"),
    ("lstm", "LSTM"),
    ("transformer", "Transformer"),
    ("tcn", "TCN"),
    ("gru_mdn", "GRU+MDN"),
    ("ensemble", "Ensemble (3 GRU+MDN)"),
]
# Slide and RESULTS tables name models by key, in backticks.
SLIDE_MODELS = [
    ("stay_still", "`stay_still`"),
    ("cv", "`cv`"),
    ("ctrv", "`ctrv`"),
    ("kalman", "`kalman`"),
    ("gru", "`gru`"),
    ("lstm", "`lstm`"),
    ("transformer", "`transformer`"),
    ("tcn", "`tcn`"),
    ("gru_mdn", "`gru_mdn` (seed 0)"),
    ("ensemble", "`ensemble` (3 seeds)"),
]
PAIRED_MODELS = [m for m in MAIN_MODELS if m[0] not in ("stay_still", "cv")]
SEED_ARMS = ["gru", "lstm", "transformer", "tcn", "gru_mdn"]


def _table(header: str, separator: str, rows: Sequence[str]) -> str:
    return "\n".join([header, separator, *rows])


def _boot(results: Path, model: str, horizon: int) -> pd.Series:
    boot = pd.read_csv(results / "bootstrap.csv")
    sel = boot[(boot["model"] == model) & (boot["horizon"] == horizon)]
    if len(sel) != 1:
        raise ValueError(f"bootstrap.csv: expected one row for {model} at +{horizon}")
    return sel.iloc[0]


def _summary(results: Path, model: str, horizon: int) -> pd.Series:
    summary = pd.read_csv(results / "summary.csv")
    sel = summary[(summary["model"] == model) & (summary["horizon"].astype(str) == str(horizon))]
    if len(sel) != 1:
        raise ValueError(f"summary.csv: expected one row for {model} at +{horizon}")
    return sel.iloc[0]


def main_table(results: Path, horizon: int) -> str:
    """Report 7.1: mean and median with vessel-cluster CIs, conformal 90% coverage and area."""
    cov = pd.read_csv(results / "coverage.csv")
    rows = []
    for key, label in MAIN_MODELS:
        b = _boot(results, key, horizon)
        c = cov[(cov["model"] == key) & (cov["horizon"] == horizon) & (cov["level"] == 0.9)]
        if len(c) != 1:
            raise ValueError(f"coverage.csv: expected one 90% row for {key} at +{horizon}")
        c = c.iloc[0]
        rows.append(
            f"| {label} | {b['mean']:,.0f} [{b['lo']:,.0f}, {b['hi']:,.0f}] | "
            f"{b['median']:,.0f} [{b['median_lo']:,.0f}, {b['median_hi']:,.0f}] | "
            f"{100 * c['conformal_cov']:.1f}% | {c['area_km2_median']:.2f} |"
        )
    return _table(
        "| Model | Mean error m [95% CI] | Median error m [95% CI] | Conformal 90% coverage "
        "| 90% region area km² (median) |",
        "|---|---|---|---:|---:|",
        rows,
    )


def paired_table(results: Path) -> str:
    """Report 7.2: mean of (model error - CV error), with the vessel-cluster 95% CI."""
    rows = []
    for key, label in PAIRED_MODELS:
        cells = []
        for horizon in HORIZONS:
            b = _boot(results, key, horizon)
            cells.append(f"{b['diff_vs_ref']:+,.0f} [{b['diff_lo']:+,.0f}, {b['diff_hi']:+,.0f}]")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return _table(
        "| Model | +10 min | +20 min | +30 min |",
        "|---|---|---|---|",
        rows,
    )


def _seeds(results: Path) -> dict[tuple[str, int], pd.Series]:
    stats = seed_summary(pd.read_csv(results / "seeds" / "summary.csv"))
    return {(str(r["arm"]), int(r["horizon_min"])): r for _, r in stats.iterrows()}


def seeds_report_table(results: Path) -> str:
    """Report 7.6: mean ± SD over seeds of the mean error."""
    stats = _seeds(results)
    labels = dict(MAIN_MODELS)
    rows = []
    for arm in SEED_ARMS:
        cells = [
            f"{stats[(arm, h)]['mean_err_m']:,.1f} ± {stats[(arm, h)]['mean_err_sd_m']:.1f}"
            for h in HORIZONS
        ]
        rows.append(f"| {labels[arm]} | " + " | ".join(cells) + " |")
    return _table(
        "| Model (3 seeds) | +10 min mean m, mean ± SD | +20 min | +30 min |",
        "|---|---|---|---|",
        rows,
    )


def seeds_slides_table(results: Path) -> str:
    """Slides: mean over seeds with the SD in brackets."""
    stats = _seeds(results)
    rows = []
    for arm in SEED_ARMS:
        cells = [
            f"{stats[(arm, h)]['mean_err_m']:,.1f} ({stats[(arm, h)]['mean_err_sd_m']:.1f})"
            for h in HORIZONS
        ]
        rows.append(f"| `{arm}` | " + " | ".join(cells) + " |")
    return _table("| Model | +10 min | +20 min | +30 min |", "|---|---|---|---|", rows)


def seeds_results_table(results: Path) -> str:
    """RESULTS.md: mean and median over seeds, one decimal, with SD."""
    stats = _seeds(results)
    rows = []
    for arm in SEED_ARMS:
        cells = []
        for h in HORIZONS:
            s = stats[(arm, h)]
            cells.append(f"{s['mean_err_m']:,.1f} ± {s['mean_err_sd_m']:.1f}")
            cells.append(f"{s['median_err_m']:,.1f} ± {s['median_err_sd_m']:.1f}")
        rows.append(f"| `{arm}` | " + " | ".join(cells) + " |")
    return _table(
        "| Model | +10 mean | +10 median | +20 mean | +20 median | +30 mean | +30 median |",
        "|---|---|---|---|---|---|---|",
        rows,
    )


def reference_table(results: Path) -> str:
    """RESULTS.md: the reference models at one decimal, from summary.csv."""
    rows = []
    for key, label in (
        ("cv", "`cv`"),
        ("ensemble", "`ensemble` (3 GRU+MDN seeds)"),
        ("tcn", "`tcn` (best single model on test)"),
    ):
        cells = []
        for h in HORIZONS:
            s = _summary(results, key, h)
            cells.append(f"{s['mean_err_m']:,.1f}")
            cells.append(f"{s['median_err_m']:,.1f}")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return _table(
        "| Model | +10 mean | +10 median | +20 mean | +20 median | +30 mean | +30 median |",
        "|---|---|---|---|---|---|---|",
        rows,
    )


def slides_mean_table(results: Path) -> str:
    rows = []
    for key, label in SLIDE_MODELS:
        cells = []
        for h in HORIZONS:
            b = _boot(results, key, h)
            cells.append(f"{b['mean']:,.1f} [{b['lo']:,.1f}, {b['hi']:,.1f}]")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return _table("| Model | +10 min | +20 min | +30 min |", "|---|---|---|---|", rows)


def slides_median_table(results: Path) -> str:
    rows = []
    for key, label in SLIDE_MODELS:
        cells = []
        for h in HORIZONS:
            b = _boot(results, key, h)
            cells.append(f"{b['median']:,.1f} [{b['median_lo']:,.1f}, {b['median_hi']:,.1f}]")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return _table("| Model | +10 min | +20 min | +30 min |", "|---|---|---|---|", rows)


# TrAISformer (ADR 0039) is one seed, scored by evaluate.py into its own folder. Its rows sit
# beside CV and GRU+MDN, read from the main results and from this folder.
TRAISFORMER_DIR = "traisformer"
TRAISFORMER_MODEL = "traisformer"
COMPARED_WITH_TRAISFORMER = [
    ("cv", "CV", False),
    ("gru_mdn", "GRU+MDN (seed 0)", False),
    (TRAISFORMER_MODEL, "TrAISformer (seed 0)", True),
]


def _folder(results: Path, in_traisformer_dir: bool) -> Path:
    return results / TRAISFORMER_DIR if in_traisformer_dir else results


def _coverage_90(folder: Path, model: str, horizon: int) -> pd.Series:
    cov = pd.read_csv(folder / "coverage.csv")
    sel = cov[(cov["model"] == model) & (cov["horizon"] == horizon) & (cov["level"] == 0.9)]
    if len(sel) != 1:
        raise ValueError(
            f"{folder.name}/coverage.csv: expected one 90% row for {model} at +{horizon}"
        )
    return sel.iloc[0]


def traisformer_report_table(results: Path) -> str:
    """Report 7.1: TrAISformer (seed 0) beside CV and GRU+MDN, mean and median with vessel CIs."""
    rows = []
    for key, label, in_dir in COMPARED_WITH_TRAISFORMER:
        folder = _folder(results, in_dir)
        means = []
        medians = []
        for h in HORIZONS:
            b = _boot(folder, key, h)
            means.append(f"{b['mean']:,.0f} [{b['lo']:,.0f}, {b['hi']:,.0f}]")
            medians.append(f"{b['median']:,.0f} [{b['median_lo']:,.0f}, {b['median_hi']:,.0f}]")
        rows.append(f"| {label} | " + " | ".join([*means, *medians]) + " |")
    return _table(
        "| Model | Mean +10 min m [95% CI] | Mean +20 min m | Mean +30 min m "
        "| Median +10 min m [95% CI] | Median +20 min m | Median +30 min m |",
        "|---|---|---|---|---|---|---|",
        rows,
    )


def traisformer_coverage_table(results: Path) -> str:
    """Report 7.1: conformal 90% coverage and its gap to nominal, in percentage points."""
    rows = []
    for key, label, in_dir in COMPARED_WITH_TRAISFORMER:
        folder = _folder(results, in_dir)
        cells = []
        for h in HORIZONS:
            cov = 100 * float(_coverage_90(folder, key, h)["conformal_cov"])
            cells.append(f"{cov:.1f}% ({cov - 90:+.1f} pp)")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return _table(
        "| Model | Coverage +10 min (gap) | Coverage +20 min (gap) | Coverage +30 min (gap) |",
        "|---|---|---|---|",
        rows,
    )


def traisformer_slides_table(results: Path) -> str:
    """Slides: mean error with the vessel-cluster 95% CI, for the three compared models."""
    rows = []
    for key, label, in_dir in COMPARED_WITH_TRAISFORMER:
        folder = _folder(results, in_dir)
        cells = []
        for h in HORIZONS:
            b = _boot(folder, key, h)
            cells.append(f"{b['mean']:,.1f} [{b['lo']:,.1f}, {b['hi']:,.1f}]")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return _table("| Model | +10 min | +20 min | +30 min |", "|---|---|---|---|", rows)


# Table name -> renderer. Every name must appear in TARGETS.
RENDERERS: dict[str, Callable[[Path], str]] = {
    "main_10": lambda r: main_table(r, 10),
    "main_20": lambda r: main_table(r, 20),
    "main_30": lambda r: main_table(r, 30),
    "paired_vs_cv": paired_table,
    "traisformer_report": traisformer_report_table,
    "traisformer_coverage": traisformer_coverage_table,
    "seeds_report": seeds_report_table,
    "slides_mean": slides_mean_table,
    "slides_median": slides_median_table,
    "slides_seeds": seeds_slides_table,
    "slides_traisformer": traisformer_slides_table,
    "results_seeds": seeds_results_table,
    "results_reference": reference_table,
}

# Document (relative to the repo root) -> table names that it holds, in document order.
TARGETS: dict[str, list[str]] = {
    "reports/report.md": [
        "main_10",
        "main_20",
        "main_30",
        "traisformer_report",
        "traisformer_coverage",
        "paired_vs_cv",
        "seeds_report",
    ],
    "reports/slides.md": ["slides_mean", "slides_median", "slides_seeds", "slides_traisformer"],
    "reports/RESULTS.md": ["results_reference", "results_seeds"],
}


def _pattern(name: str) -> re.Pattern[str]:
    return re.compile(
        rf"(<!-- BEGIN TABLE:{re.escape(name)} -->\n).*?(\n<!-- END TABLE:{re.escape(name)} -->)",
        re.DOTALL,
    )


def wrap_block(name: str, table: str) -> str:
    """The block ``name`` with its BEGIN and END markers around ``table``."""
    return f"<!-- BEGIN TABLE:{name} -->\n{table}\n<!-- END TABLE:{name} -->"


def replace_block(text: str, name: str, table: str) -> str:
    """Replace the body of the block ``name``. The block must occur exactly once."""
    pattern = _pattern(name)
    found = pattern.findall(text)
    if len(found) != 1:
        raise ValueError(f"expected one block TABLE:{name}, found {len(found)}")
    return pattern.sub(lambda m: m.group(1) + table + m.group(2), text)


def render_all(results: Path) -> dict[str, str]:
    return {name: RENDERERS[name](results) for names in TARGETS.values() for name in names}


def stale_blocks(results: Path, root: Path = ROOT) -> list[str]:
    """Return ``<file>:<table>`` for every committed block that differs from the CSVs."""
    rendered = render_all(results)
    stale = []
    for doc, names in TARGETS.items():
        text = (root / doc).read_text(encoding="utf-8")
        for name in names:
            match = _pattern(name).search(text)
            if match is None:
                raise ValueError(f"{doc}: block TABLE:{name} is missing")
            expected = wrap_block(name, rendered[name])
            if match.group(0) != expected:
                stale.append(f"{doc}:{name}")
    return stale


def write_all(results: Path, root: Path = ROOT) -> None:
    rendered = render_all(results)
    for doc, names in TARGETS.items():
        path = root / doc
        text = path.read_text(encoding="utf-8")
        for name in names:
            text = replace_block(text, name, rendered[name])
        path.write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS, help="results directory")
    parser.add_argument(
        "--check", action="store_true", help="do not write; exit 1 if a block is stale"
    )
    args = parser.parse_args(argv)
    if args.check:
        stale = stale_blocks(args.results)
        for item in stale:
            print(f"stale: {item}")
        return 1 if stale else 0
    write_all(args.results)
    print("Wrote the table blocks in", ", ".join(TARGETS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
