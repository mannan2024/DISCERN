"""Atomic and resumable checkpoint I/O."""
from __future__ import annotations

import os
import random
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def _rng_state() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(state: Dict[str, Any]) -> None:
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if state.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
    except Exception:
        pass


def save_checkpoint(
    path: str | os.PathLike,
    model: torch.nn.Module,
    opt: Optional[torch.optim.Optimizer] = None,
    sched: Optional[Any] = None,
    scaler: Optional[Any] = None,
    epoch: int = 0,
    best_val_f1: float = 0.0,
    extra: Optional[dict] = None,
) -> None:
    """Save an atomic checkpoint using a temporary file and sync."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": model.state_dict(),
        "opt": opt.state_dict() if opt is not None else None,
        "sched": sched.state_dict() if sched is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_val_f1": best_val_f1,
        "rng": _rng_state(),
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(ckpt, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def is_readable(path: str | os.PathLike) -> bool:
    """Fast check validating whether the file is an intact PyTorch zip archive."""
    try:
        with zipfile.ZipFile(path) as z:
            return bool(z.namelist())
    except Exception:
        return False


def latest_valid_checkpoint(
    ckpt_dir: str | os.PathLike, prefer: str = "last.pt"
) -> Optional[Path]:
    """Find the latest uncorrupted checkpoint in ckpt_dir."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return None
    preferred = ckpt_dir / prefer
    fallbacks = sorted(
        (p for p in ckpt_dir.glob("*.pt") if p != preferred),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for p in [preferred, *fallbacks]:
        if p.exists() and is_readable(p):
            return p
    return None


def load_checkpoint(
    path: str | os.PathLike,
    model: torch.nn.Module,
    opt: Optional[torch.optim.Optimizer] = None,
    sched: Optional[Any] = None,
    scaler: Optional[Any] = None,
    map_location: str = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    """Load model weights and optionally optimizer, scheduler, and scaler states."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state, strict=strict)

    if opt is not None and ckpt.get("opt") is not None:
        opt.load_state_dict(ckpt["opt"])
    if sched is not None and ckpt.get("sched") is not None:
        sched.load_state_dict(ckpt["sched"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if "rng" in ckpt:
        _restore_rng(ckpt["rng"])
    return ckpt
