"""Plot the VES-7 conditional-coverage figure from the committed results CSV.

Usage::

    uv run python scripts/plot_conditional_coverage.py \\
        --csv reports/results/conditional_coverage.csv \\
        --out reports/figures/conditional_coverage.png

Reads the CSV only. No predictions and no models are needed.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from aistraj.viz import figures, style  # noqa: E402


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--csv", type=Path, default=Path("reports/results/conditional_coverage.csv")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("reports/figures/conditional_coverage.png")
    )
    args = parser.parse_args(argv)
    style.apply_style()
    df = pd.read_csv(args.csv)
    out = figures.plot_conditional_coverage(df, args.out)
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
