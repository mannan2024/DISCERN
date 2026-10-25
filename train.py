"""DISCERN Training Pipeline.

Full training, checkpointing, evaluation, and analytical figure generation for DISCERN.

Usage:
  # Train on LEVIR-CD
  python train.py --dataset levir --data-root /path/to/datasets

  # Train across all three benchmark datasets
  python train.py --datasets levir dsifn whu --seeds 42

  # Quick 2-epoch sanity run
  python train.py --dataset levir --smoke
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets.cd_dataset import eval_items, get_triples
from models.discern import build_discern
from models.losses import total_loss
from utils import checkpoint as ckpt_io
from utils import config as cfgmod
from utils import engine
from utils import registry
from utils import viz


def resolve_run_config(dataset: str, seed: int, args: argparse.Namespace) -> dict:
    overrides = {
        "run": {"family": "full", "variant": "discern", "dataset": dataset, "seed": seed},
        "data": {"root": args.data_root, "cache": args.cache},
        "optim": {"epochs": args.epochs, "batch": args.batch},
        "runtime": {"num_workers": args.num_workers},
        "model": {"pretrained": not args.no_pretrained},
    }
    if args.lr is not None:
        overrides.setdefault("optim", {})["lr"] = args.lr

    # DSIFN uses invariance weight 1.0 due to stronger seasonal/illumination domain shifts
    if dataset == "dsifn":
        overrides.setdefault("loss", {})["weights"] = {"inv": 1.0}

    cfg = cfgmod.build_config(overrides)
    if args.smoke:
        cfg["optim"]["epochs"] = min(cfg["optim"]["epochs"], 2)
        cfg["ckpt"]["save_epoch50"] = False
    return cfg


def make_forward_and_loss(cfg: dict):
    w = cfg["loss"]["weights"]
    focal = cfg["loss"]["focal"]
    deps = cfg["loss"]["dice_eps"]
    use_inv = cfg["model"]["use_invariance"] and cfg["model"]["use_tfd"]
    use_bnd = cfg["model"]["use_boundary"]

    def forward_and_loss(model, batch, device):
        x1 = batch["x1"].to(device, non_blocking=True)
        x2 = batch["x2"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        ybnd = batch["ybnd"].to(device, non_blocking=True)
        x1a = batch["x1a"].to(device) if (use_inv and "x1a" in batch) else None
        x2a = batch["x2a"].to(device) if (use_inv and "x2a" in batch) else None

        change, boundary, aux = model(x1, x2, x1a, x2a)
        return total_loss(
            change,
            boundary,
            aux,
            y,
            ybnd,
            weights=w,
            focal=focal,
            dice_eps=deps,
            use_boundary=use_bnd,
        )

    return forward_and_loss


def discern_logits(model):
    return lambda a, b: model(a, b)[0]


def run_single_experiment(dataset: str, seed: int, args: argparse.Namespace) -> None:
    cfg = resolve_run_config(dataset, seed, args)
    run_id = cfgmod.run_id(cfg)
    chash = cfgmod.config_hash(cfg)
    run_dir = Path(args.out_root) / f"{dataset}_seed{seed}"

    if args.dry_run:
        print(f"[Dry Run] {run_id} -> {run_dir} (Hash: {chash})")
        return

    if not args.no_resume and registry.stage_done(args.results, run_id, "eval", chash) and (run_dir / "eval" / "test_metrics.json").exists():
        print(f"[Skip] {run_id} is already complete (Hash: {chash}).")
        return

    cfgmod.set_seed(seed, cfg["runtime"]["cudnn_benchmark"], cfg["runtime"]["deterministic"])
    cfgmod.freeze_config(cfg, run_dir)

    device = args.device
    if not torch.cuda.is_available() and device.startswith("cuda"):
        print("[Notice] CUDA not detected. Falling back to CPU.")
        device = "cpu"
        cfg["optim"]["amp"] = False

    model = build_discern(cfg).to(device)
    print(f"\n{'='*70}\n[Run] {run_id} | Device: {device} | Params: {engine.count_params(model):.2f}M\n{'='*70}")

    train_loader = engine.build_train_loader(cfg, photometric=True, qa=not args.no_qa)
    val_items = engine.build_eval_items(cfg, "val", qa=False)
    test_items = engine.build_eval_items(cfg, "test", qa=False)

    forward_loss_fn = make_forward_and_loss(cfg)

    # Train
    engine.fit(
        model,
        cfg,
        run_dir,
        forward_loss_fn,
        discern_logits,
        train_loader,
        val_items,
        device=device,
        resume=not args.no_resume,
    )

    # Evaluate best checkpoint
    best_path = run_dir / "checkpoints" / "best.pt"
    if best_path.exists():
        ckpt_io.load_checkpoint(best_path, model, map_location=device, strict=True)

    eval_out = engine.evaluate_run(
        model,
        cfg,
        run_dir,
        discern_logits,
        test_items,
        device=device,
        write_predictions=True,
    )

    # Optional 50-epoch checkpoint evaluation
    if cfg["ckpt"].get("save_epoch50", False):
        ep50 = run_dir / "checkpoints" / "epoch_50.pt"
        if ep50.exists():
            ckpt_io.load_checkpoint(ep50, model, map_location=device, strict=True)
            engine.evaluate_run(
                model,
                cfg,
                run_dir,
                discern_logits,
                test_items,
                device=device,
                tag="50ep",
                write_predictions=False,
            )

    # Generate analytical publication figures
    if not args.no_figures:
        viz.make_run_figures(run_dir)

    registry.update_manifest(
        args.results,
        run_id,
        cfg,
        chash,
        stages={"train": "done", "eval": "done"},
        metrics=eval_out["global"],
    )


def main():
    parser = argparse.ArgumentParser(description="Train DISCERN Remote Sensing Change Detection.")
    parser.add_argument("--dataset", choices=cfgmod.DATASETS, default=None, help="Target dataset.")
    parser.add_argument("--datasets", nargs="+", choices=cfgmod.DATASETS, default=None, help="Target datasets.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="List of random seeds.")
    parser.add_argument("--epochs", type=int, default=100, help="Total training epochs.")
    parser.add_argument("--batch", type=int, default=8, help="Per-GPU batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Peak learning rate (default: 1e-4).")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers.")
    parser.add_argument("--data-root", default=cfgmod.DEFAULT_DATA_ROOT, help="Path to datasets root.")
    parser.add_argument("--cache", default="./data_cache", help="Cache and QA directory.")
    parser.add_argument("--out-root", default="./experiments", help="Output experiments directory.")
    parser.add_argument("--results", default="./results", help="Results ledger directory.")
    parser.add_argument("--device", default="cuda", help="Execution device (cuda/cpu).")
    parser.add_argument("--no-pretrained", action="store_true", help="Initialize backbone from scratch.")
    parser.add_argument("--no-figures", action="store_true", help="Skip analytical figure rendering.")
    parser.add_argument("--no-qa", action="store_true", help="Bypass WHU QA gate.")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume from existing checkpoint.")
    parser.add_argument("--dry-run", action="store_true", help="Print experiment execution plan and exit.")
    parser.add_argument("--smoke", action="store_true", help="Execute 2-epoch sanity check.")
    args = parser.parse_args()

    datasets = args.datasets or ([args.dataset] if args.dataset else ["levir", "dsifn", "whu"])
    seeds = args.seeds or [args.seed]

    for ds in datasets:
        for sd in seeds:
            run_single_experiment(ds, sd, args)


if __name__ == "__main__":
    main()
