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

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
# The CSVs the tables read. Copied into a temporary tree for the drift test below.
INPUTS = ["bootstrap.csv", "coverage.csv", "summary.csv", "seeds/summary.csv"]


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


def test_every_block_in_a_document_is_registered() -> None:
    for doc, names in tables.TARGETS.items():
        text = (ROOT / doc).read_text(encoding="utf-8")
        found = re.findall(r"<!-- BEGIN TABLE:([A-Za-z0-9_]+) -->", text)
        assert found == names, doc


def test_drift_is_detected(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    results = root / "reports" / "results"
    for name in INPUTS:
        (results / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RESULTS / name, results / name)
    for doc in tables.TARGETS:
        (root / doc).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / doc, root / doc)
    assert tables.stale_blocks(results, root) == []

    boot = results / "bootstrap.csv"
    lines = boot.read_text(encoding="utf-8").splitlines()
    gru = next(i for i, line in enumerate(lines) if line.startswith("gru,10,"))
    fields = lines[gru].split(",")
    fields[2] = str(float(fields[2]) + 1.0)  # mean error, nudged by 1 m
    lines[gru] = ",".join(fields)
    boot.write_text("\n".join(lines) + "\n", encoding="utf-8")

    stale = tables.stale_blocks(results, root)
    assert "reports/report.md:main_10" in stale
    assert "reports/slides.md:slides_mean" in stale
    assert "reports/report.md:main_20" not in stale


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
