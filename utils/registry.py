"""Ledger and stage tracker for reproducible and idempotent experiments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


def _load(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}
    return {}


def update_manifest(
    results_dir: str,
    run_id: str,
    cfg: dict,
    config_hash: str,
    stages: Dict[str, str],
    metrics: Dict[str, float],
) -> None:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "manifest.json"
    man = _load(path)
    runs = man.setdefault("runs", {})
    runs[run_id] = {
        "run_id": run_id,
        "family": cfg["run"].get("family", "full"),
        "variant": cfg["run"].get("variant", "discern"),
        "dataset": cfg["run"].get("dataset", "levir"),
        "seed": cfg["run"].get("seed", 42),
        "config_hash": config_hash,
        "stages": stages,
        "metrics": metrics,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(man, indent=2))
    tmp.replace(path)


def stage_done(results_dir: str, run_id: str, stage: str, config_hash: str) -> bool:
    man = _load(Path(results_dir) / "manifest.json")
    r = man.get("runs", {}).get(run_id)
    if not r or r.get("config_hash") != config_hash:
        return False
    return r.get("stages", {}).get(stage) == "done"
