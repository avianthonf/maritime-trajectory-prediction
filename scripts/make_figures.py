"""Regenerate every static report figure from the evaluation outputs.

Reads ``summary.csv``, ``coverage_curve.csv``, the breakdowns, ``bootstrap.csv``,
``per_window_errors.npz``, ``meta.json`` and ``calibrators/`` from ``--results``, the training logs
of the finished runs matched by ``--runs-glob`` (forecasts, default ``runs/v_*_s0``) and by
``--curves-glob`` (training curves, every seed), and ``test.npz``
from ``--data-dir`` (for the coverage map, the case panels, the GIF and the interactive views).
Writes the PNGs, the GIF and ``README.md`` to ``--out``, and the HTML views to their paths.
Nothing is trained.

Every optional figure is on by default; ``--no-<name>`` skips one. With no arguments the run
reproduces the committed v5 figure set (see ``reports/figures/README.md``)::

    OMP_NUM_THREADS=1 uv run python scripts/make_figures.py
"""

from __future__ import annotations

import argparse
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from aistraj.viz.report import (
    DEFAULT_CURVES_GLOB,
    DEFAULT_RUNS_GLOB,
    Extras,
    build_report,
    resolve_run_dirs,
)


def _command(argv: Sequence[str]) -> str:
    args = " ".join(shlex.quote(a) for a in argv)
    return f"OMP_NUM_THREADS=1 uv run python scripts/make_figures.py {args}".rstrip()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("runs/eval_vessel_v5"))
    parser.add_argument(
        "--runs-glob",
        default=DEFAULT_RUNS_GLOB,
        help="glob of the finished run directories for the forecasts, unless --model-runs is "
        "given (default: %(default)s; traisformer runs are skipped)",
    )
    parser.add_argument(
        "--curves-glob",
        default=DEFAULT_CURVES_GLOB,
        help="glob of the finished run directories for the training curves, all seeds "
        "(default: %(default)s; traisformer runs are skipped)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/773ce47f2150/main"))
    parser.add_argument("--out", type=Path, default=Path("reports/figures"))
    parser.add_argument("--map-out", type=Path, default=Path("reports/maps/cases.html"))
    parser.add_argument("--no-map", action="store_true", help="skip the interactive folium map")
    parser.add_argument(
        "--case-levels",
        type=float,
        nargs="+",
        default=[0.5, 0.9],
        help="conformal levels drawn in the case panels (default: 0.5 0.9; 0.9 alone for the "
        "90 % region only)",
    )
    parser.add_argument(
        "--skill",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skill against CV: skill_vs_cv.png and skill_vs_cv_by_segment.png (needs skill.csv; "
        "--no-skill to skip)",
    )
    parser.add_argument(
        "--density",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="error by traffic density: error_by_density.png (needs breakdown_density.csv; "
        "--no-density to skip)",
    )
    parser.add_argument(
        "--spatial",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="grid maps over the coastline: error_map_30min.png and skill_map_30min.png "
        "(--no-spatial to skip)",
    )
    parser.add_argument(
        "--case-studies",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="harbour-approach and crossing-traffic case panels (needs the density sidecar; "
        "--no-case-studies to skip)",
    )
    parser.add_argument(
        "--model-runs",
        type=Path,
        nargs="+",
        default=None,
        help="run directories for the forecasts in the case panels, instead of --runs-glob",
    )
    parser.add_argument(
        "--space-time",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="3D space-time view of up to four cases: trajectory_3d.png and the HTML below "
        "(--no-space-time to skip)",
    )
    parser.add_argument(
        "--space-time-out",
        type=Path,
        default=Path("reports/maps/trajectory_3d.html"),
        help="HTML path of the interactive 3D view (default: reports/maps/trajectory_3d.html)",
    )
    parser.add_argument(
        "--trips",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="animated map of one busy test period, with three highlighted forecasts (HTML below; "
        "--no-trips to skip)",
    )
    parser.add_argument(
        "--trips-out",
        type=Path,
        default=Path("reports/maps/trips.html"),
        help="HTML path of the animated map (default: reports/maps/trips.html)",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else list(argv))
    raw = sys.argv[1:] if argv is None else list(argv)

    run_dirs = resolve_run_dirs(args.runs_glob)
    curve_dirs = resolve_run_dirs(args.curves_glob)
    print(f"training-curve runs ({args.curves_glob}): {', '.join(d.name for d in curve_dirs)}")
    print(f"runs ({args.runs_glob}): {', '.join(d.name for d in run_dirs) or 'none'}")
    data_dir = args.data_dir if args.data_dir.is_dir() else None
    if data_dir is None:
        print(f"{args.data_dir} not found: data-based figures will be skipped")
    records = build_report(
        results=args.results,
        data_dir=data_dir,
        out=args.out,
        map_out=None if args.no_map else args.map_out,
        command=_command(raw),
        run_dirs=run_dirs,
        curve_dirs=curve_dirs,
        region_levels=tuple(args.case_levels),
        extras=Extras(
            skill=args.skill,
            density=args.density,
            spatial=args.spatial,
            case_studies=args.case_studies,
            space_time=args.space_time,
            space_time_html=args.space_time_out,
            trips=args.trips,
            trips_html=args.trips_out,
        ),
        model_runs=args.model_runs,
        runs_glob=args.runs_glob,
    )
    for rec in records:
        path = args.out / rec.file
        size = path.stat().st_size if path.exists() else 0
        print(f"{path} {size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
