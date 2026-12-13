"""Every ablation and eval config under configs/ must parse with the validators of its tool."""

from __future__ import annotations

from pathlib import Path

import yaml

from aistraj.eval import run as eval_run
from aistraj.train import loop as trainer

REPO = Path(__file__).resolve().parents[1]
ABLATIONS = sorted((REPO / "configs" / "ablations").glob("*.yaml"))


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_ablation_configs_resolve_and_are_named_abl() -> None:
    assert len(ABLATIONS) >= 10
    names = []
    for path in ABLATIONS:
        raw = _load(path)
        cfg = trainer.resolve_config(raw)
        assert cfg["name"].startswith("abl_"), path.name
        assert cfg["threads"] == 2 and cfg["max_windows"] == 100000, path.name
        names.append(cfg["name"])
    assert len(set(names)) == len(names)


def test_init_from_points_at_an_ablation_run_that_has_a_config() -> None:
    names = {_load(p)["name"] for p in ABLATIONS}
    for path in ABLATIONS:
        init = _load(path).get("init_from")
        if init:
            assert Path(init).parent.name in names, path.name


def test_eval_ablation_configs_resolve_and_name_existing_runs() -> None:
    run_names = {_load(p)["name"] for p in ABLATIONS}
    for file_name in ("eval_ablations.yaml", "eval_transfer.yaml"):
        cfg = eval_run.resolve_config(_load(REPO / "configs" / file_name))
        for entry in cfg["models"]:
            if entry["kind"] == "baseline":
                continue
            for d in entry.get("run_dirs") or [entry["run_dir"]]:
                assert Path(d).name in run_names, (file_name, d)
