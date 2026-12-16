"""The generated result tables in the report, slides and RESULTS match the committed CSVs (VES-14).

Reads only reports/results/*.csv and the three documents. Runs in well under a second, so it
belongs in ``make test``.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
# The CSVs the tables read. Copied into a temporary tree for the drift test below.
INPUTS = [
    "bootstrap.csv",
    "coverage.csv",
    "summary.csv",
    "seeds/summary.csv",
    "traisformer/bootstrap.csv",
    "traisformer/coverage.csv",
]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "make_report_tables", ROOT / "scripts" / "make_report_tables.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tables = _load()


def test_committed_blocks_match_the_csvs() -> None:
    assert tables.stale_blocks(RESULTS, ROOT) == []


# The section blocks that make_results_md writes into RESULTS.md (ADR 0044). They are not
# renderers of make_report_tables, so the registry check skips them.
RESULTS_SECTION_BLOCKS = {
    "results_header",
    "results_headline",
    "results_differences",
    "results_coverage",
    "results_breakdown_ship_group",
    "results_breakdown_speed_band",
    "results_breakdown_manoeuvre",
    "results_density",
    "results_unflagged",
    "results_robust",
    "results_skill",
    "results_sanity",
    "results_reference_section",
    "results_seeds_section",
}


def test_every_block_in_a_document_is_registered() -> None:
    for doc, names in tables.TARGETS.items():
        text = (ROOT / doc).read_text(encoding="utf-8")
        found = re.findall(r"<!-- BEGIN TABLE:([A-Za-z0-9_]+) -->", text)
        found = [name for name in found if name not in RESULTS_SECTION_BLOCKS]
        assert found == names, doc


def _copy_tree(tmp_path: Path) -> tuple[Path, Path]:
    """A scratch repo with the input CSVs and the three documents, as committed."""
    root = tmp_path / "repo"
    results = root / "reports" / "results"
    for name in INPUTS:
        (results / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RESULTS / name, results / name)
    for doc in tables.TARGETS:
        (root / doc).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / doc, root / doc)
    return root, results


# One cell per input CSV, each feeding a known block. The nudge must mark exactly those blocks.
DRIFT_CASES = [
    pytest.param(
        "bootstrap.csv",
        {"model": "gru", "horizon": 10},
        "mean",
        1.0,
        {"reports/report.md:main_10", "reports/slides.md:slides_mean"},
        id="bootstrap",
    ),
    pytest.param(
        "coverage.csv",
        {"model": "gru", "horizon": 10, "level": 0.9},
        "conformal_cov",
        0.01,
        {"reports/report.md:main_10"},
        id="coverage",
    ),
    pytest.param(
        "summary.csv",
        {"model": "cv", "horizon": 10},
        "mean_err_m",
        1.0,
        {"reports/RESULTS.md:results_reference"},
        id="summary",
    ),
    pytest.param(
        "traisformer/bootstrap.csv",
        {"model": "traisformer", "horizon": 10},
        "mean",
        1.0,
        {"reports/report.md:traisformer_report", "reports/slides.md:slides_traisformer"},
        id="traisformer_bootstrap",
    ),
    pytest.param(
        "traisformer/coverage.csv",
        {"model": "traisformer", "horizon": 10, "level": 0.9},
        "conformal_cov",
        0.01,
        {"reports/report.md:traisformer_coverage"},
        id="traisformer_coverage",
    ),
    pytest.param(
        "seeds/summary.csv",
        {"model": "gru_s0", "horizon": 10},
        "mean_err_m",
        1.0,
        {
            "reports/report.md:seeds_report",
            "reports/slides.md:slides_seeds",
            "reports/RESULTS.md:results_seeds",
        },
        id="seeds",
    ),
]


@pytest.mark.parametrize(("csv", "where", "column", "delta", "expected"), DRIFT_CASES)
def test_drift_is_detected_per_input(
    tmp_path: Path,
    csv: str,
    where: dict[str, object],
    column: str,
    delta: float,
    expected: set[str],
) -> None:
    root, results = _copy_tree(tmp_path)
    assert tables.stale_blocks(results, root) == []

    path = results / csv
    df = pd.read_csv(path)
    mask = pd.Series(True, index=df.index)
    for key, value in where.items():
        mask &= df[key].astype(str) == str(value)
    assert mask.sum() == 1, f"{csv}: {where} must pick one row"
    df.loc[mask, column] = df.loc[mask, column] + delta
    df.to_csv(path, index=False)

    assert set(tables.stale_blocks(results, root)) == expected


def test_results_md_writer_output_passes_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """make_results_md writes the two RESULTS blocks, so step 6 then 6b of the README works."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "make_results_md", ROOT / "scripts" / "make_results_md.py"
    )
    assert spec is not None and spec.loader is not None
    writer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(writer)

    root = tmp_path / "repo"
    (root / "reports").mkdir(parents=True)
    for doc in tables.TARGETS:
        shutil.copy(ROOT / doc, root / doc)
    (root / "reports" / "RESULTS.md").write_text(writer.build(RESULTS), encoding="utf-8")
    assert tables.stale_blocks(RESULTS, root) == []


def test_replace_block_touches_only_the_block() -> None:
    text = "before\n<!-- BEGIN TABLE:x -->\nold\n<!-- END TABLE:x -->\nafter\n"
    out = tables.replace_block(text, "x", "new")
    assert out == "before\n<!-- BEGIN TABLE:x -->\nnew\n<!-- END TABLE:x -->\nafter\n"


def test_replace_block_refuses_a_missing_or_duplicated_block() -> None:
    with pytest.raises(ValueError):
        tables.replace_block("no markers", "x", "new")
    twice = "<!-- BEGIN TABLE:x -->\na\n<!-- END TABLE:x -->\n" * 2
    with pytest.raises(ValueError):
        tables.replace_block(twice, "x", "new")
