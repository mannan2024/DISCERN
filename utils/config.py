"""Canonical configuration schema, hashing, and deterministic seeding."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

DEFAULT_DATA_ROOT = os.environ.get("DISCERN_DATA_ROOT", "./data")
DATASETS = ("levir", "dsifn", "whu")


def default_config() -> Dict[str, Any]:
    """Single canonical configuration reference defining all hyper-parameters."""
    return {
        "run": {
            "family": "full",
            "variant": "discern",
            "dataset": "levir",
            "seed": 42,
        },
        "data": {
            "root": DEFAULT_DATA_ROOT,
            "cache": "./data_cache",
            "tile": 256,
            "eval_stride": 256,
            "crop_jitter": False,
        },
        "model": {
            "backbone": "mit_b1",          # MiT-B1 via SMP; ResNet34 fallback via timm
            "out_indices": [0, 1, 2, 3],   # ResNet fallback auto-switches to [1, 2, 3, 4]
            "content_ratio": 0.75,
            "embed_dim": 128,
            "dec_dim": 128,
            "use_tfd": True,
            "use_invariance": True,
            "use_boundary": True,
            "use_align": True,
            "align_scales": [2, 3],
            "max_off": 3.0,
            "pretrained": True,
        },
        "loss": {
            "weights": {"bnd": 0.5, "inv": 0.5, "rec": 0.1, "dec": 0.01, "flow": 0.1},
            "focal": {"alpha": 0.25, "gamma": 2.0},
            "dice_eps": 1.0,
        },
        "optim": {
            "name": "adamw",
            "lr": 1.0e-4,
            "weight_decay": 1.0e-2,
            "batch": 8,
            "grad_accum": 1,
            "epochs": 100,
            "warmup_epochs": 5,
            "scheduler": "cosine",
            "amp": True,
        },
        "runtime": {
            "num_workers": 4,
            "cudnn_benchmark": True,
            "deterministic": False,
        },
        "eval": {
            "threshold": 0.5,
            "prob_format": "png_uint8",
            "exclude_empty_gt_from_per_image": True,
        },
        "ckpt": {
            "last_every_epoch": True,
            "save_epoch50": True,
            "keep_epoch_every": 25,
        },
    }


def deep_merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively merge dictionary `override` onto a copy of `base`."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def build_config(overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Resolve the canonical configuration with given overrides applied."""
    cfg = deep_merge(default_config(), overrides or {})
    # Adjust feature out_indices if a ResNet backbone is requested
    if cfg["model"]["backbone"].startswith("resnet") and cfg["model"]["out_indices"] == [0, 1, 2, 3]:
        cfg["model"]["out_indices"] = [1, 2, 3, 4]
    return cfg


def _normalise(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _normalise(obj[k]) for k in sorted(obj)}
    if isinstance(obj, (list, tuple)):
        return [_normalise(x) for x in obj]
    if isinstance(obj, float):
        return round(obj, 10)
    return obj


def config_hash(cfg: Dict[str, Any]) -> str:
    """Compute deterministic SHA1 hash over normalized configuration."""
    payload = json.dumps(_normalise(cfg), sort_keys=True).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


def freeze_config(cfg: Dict[str, Any], run_dir: str | os.PathLike) -> str:
    """Write frozen configuration and SHA1 hash to <run_dir>/config.yaml."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_copy = copy.deepcopy(cfg)
    chash = config_hash(cfg_copy)
    cfg_copy["_hash"] = chash
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg_copy, f, sort_keys=False)
    return chash


def run_id(cfg: Dict[str, Any]) -> str:
    r = cfg["run"]
    return f"{r.get('family', 'full')}__{r.get('variant', 'discern')}__{r.get('dataset', 'levir')}__seed{r.get('seed', 42)}"


def set_seed(seed: int, cudnn_benchmark: bool = True, deterministic: bool = False) -> None:
    """Seed random, numpy, and PyTorch for reproducible runs."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = cudnn_benchmark
    if deterministic:
        torch.backends.cudnn.benchmark = False
