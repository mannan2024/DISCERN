"""PyTorch training, validation, and evaluation engine for DISCERN."""
from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from datasets.cd_dataset import (
    NATIVE_SIZE,
    EvalItem,
    TileDataset,
    build_tile_index,
    eval_items,
    get_triples,
)
from . import checkpoint as ckpt_io
from . import metrics as metricsmod
from .infer import sliding_window_predict
from .viz import error_map_rgb


# --------------------------------------------------------------------------- #
# Dataloaders
# --------------------------------------------------------------------------- #
def build_train_loader(cfg: dict, photometric: bool = True, qa: bool = True) -> DataLoader:
    ds_name = cfg["run"]["dataset"]
    trips = get_triples(
        ds_name, cfg["data"]["root"], cfg["data"]["cache"], "train", qa=qa
    )
    native = NATIVE_SIZE.get(ds_name, 512)
    idx = build_tile_index(trips, native, cfg["data"]["tile"])
    tds = TileDataset(
        idx,
        train=True,
        photometric=photometric,
        crop_jitter=cfg["data"].get("crop_jitter", False),
    )
    return DataLoader(
        tds,
        batch_size=cfg["optim"]["batch"],
        shuffle=True,
        num_workers=cfg["runtime"]["num_workers"],
        pin_memory=True,
        drop_last=True,
        persistent_workers=(cfg["runtime"]["num_workers"] > 0),
    )


def build_eval_items(cfg: dict, split: str, qa: bool = False) -> List[EvalItem]:
    ds_name = cfg["run"]["dataset"]
    trips = get_triples(
        ds_name, cfg["data"]["root"], cfg["data"]["cache"], split, qa=qa
    )
    return eval_items(trips)


# --------------------------------------------------------------------------- #
# Learning Rate Scheduler: Linear Warmup -> Cosine Annealing
# --------------------------------------------------------------------------- #
def warmup_cosine(optimizer: torch.optim.Optimizer, warmup_iters: int, total_iters: int):
    def fn(it: int) -> float:
        if it < warmup_iters:
            return float(it + 1) / max(1, warmup_iters)
        p = float(it - warmup_iters) / max(1, total_iters - warmup_iters)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


# --------------------------------------------------------------------------- #
# Validation F1 Hook
# --------------------------------------------------------------------------- #
@torch.no_grad()
def quick_val_f1(
    model: torch.nn.Module,
    val_items: List[EvalItem],
    logits_fn: Callable,
    cfg: dict,
    device: str,
    max_items: int = 32,
) -> float:
    model.eval()
    acc = metricsmod.GlobalAccumulator()
    items = val_items[:max_items]
    fn = logits_fn(model)
    for it in items:
        x1, x2, gt = it.load()
        prob = sliding_window_predict(
            fn,
            x1,
            x2,
            tile=cfg["data"]["tile"],
            stride=cfg["data"]["eval_stride"],
            device=device,
            amp=cfg["optim"]["amp"],
        )
        pred = (prob >= cfg["eval"]["threshold"]).astype(np.uint8)
        acc.update(pred, gt)
    return acc.compute()["F1"]


# --------------------------------------------------------------------------- #
# Training Loop
# --------------------------------------------------------------------------- #
def fit(
    model: torch.nn.Module,
    cfg: dict,
    run_dir: str | Path,
    forward_and_loss: Callable,
    logits_fn: Callable,
    train_loader: DataLoader,
    val_items: List[EvalItem],
    device: str = "cuda",
    resume: bool = True,
) -> dict:
    run_dir = Path(run_dir)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    o = cfg["optim"]
    model = model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"]
    )
    steps_per_epoch = max(1, len(train_loader) // o["grad_accum"])
    total_iters = o["epochs"] * steps_per_epoch
    warmup_iters = o["warmup_epochs"] * steps_per_epoch
    sched = warmup_cosine(opt, warmup_iters, total_iters)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(o["amp"] and device.startswith("cuda"))
    )

    start_epoch, best_f1 = 0, 0.0
    last_path = run_dir / "checkpoints" / "last.pt"
    if resume:
        src = ckpt_io.latest_valid_checkpoint(run_dir / "checkpoints")
        if src is not None:
            c = ckpt_io.load_checkpoint(
                src, model, opt, sched, scaler, map_location=device
            )
            start_epoch = c["epoch"] + 1
            best_f1 = c.get("best_val_f1", 0.0)
            print(f"[Resume] Loaded {src.name} at epoch {start_epoch} (best Val F1: {best_f1:.4f})")

    metrics_csv = logs_dir / "metrics.csv"
    if start_epoch == 0:
        with open(metrics_csv, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "loss", "val_f1", "lr", "sec"])
    else:
        _truncate_metrics(metrics_csv, start_epoch)

    tb = _maybe_tb(logs_dir)
    use_amp = o["amp"] and device.startswith("cuda")

    for epoch in range(start_epoch, o["epochs"]):
        model.train()
        t0 = time.time()
        run_loss, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)

        for i, batch in enumerate(train_loader):
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss, logdict = forward_and_loss(model, batch, device)

            scaler.scale(loss / o["grad_accum"]).backward()

            if (i + 1) % o["grad_accum"] == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()

            run_loss += float(loss.detach())
            nb += 1

        avg_loss = run_loss / max(1, nb)
        val_f1 = (
            quick_val_f1(model, val_items, logits_fn, cfg, device)
            if val_items
            else 0.0
        )
        dt = time.time() - t0
        lr_now = opt.param_groups[0]["lr"]

        log_str = (
            f"Epoch {epoch + 1:03d}/{o['epochs']:03d} | "
            f"Loss: {avg_loss:.4f} | Val F1: {val_f1:.4f} | "
            f"LR: {lr_now:.2e} | Time: {dt:.1f}s"
        )
        print(log_str)
        with open(logs_dir / "train.log", "a") as f:
            f.write(log_str + "\n")

        with open(metrics_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch,
                f"{avg_loss:.6f}",
                f"{val_f1:.6f}",
                f"{lr_now:.6e}",
                f"{dt:.1f}",
            ])

        if tb is not None:
            tb.add_scalar("train/loss", avg_loss, epoch)
            tb.add_scalar("val/f1", val_f1, epoch)

        # Checkpoints
        if cfg["ckpt"].get("last_every_epoch", True):
            ckpt_io.save_checkpoint(
                last_path, model, opt, sched, scaler, epoch, best_f1
            )
        if val_f1 > best_f1:
            best_f1 = val_f1
            ckpt_io.save_checkpoint(
                run_dir / "checkpoints" / "best.pt",
                model,
                opt,
                sched,
                scaler,
                epoch,
                best_f1,
            )
        if cfg["ckpt"].get("save_epoch50", False) and (epoch + 1) == 50:
            ckpt_io.save_checkpoint(
                run_dir / "checkpoints" / "epoch_50.pt",
                model,
                opt,
                sched,
                scaler,
                epoch,
                best_f1,
            )
        keep = cfg["ckpt"].get("keep_epoch_every", 0)
        if keep and (epoch + 1) % keep == 0:
            ckpt_io.save_checkpoint(
                run_dir / "checkpoints" / f"epoch_{epoch + 1}.pt",
                model,
                opt,
                sched,
                scaler,
                epoch,
                best_f1,
            )

    if tb is not None:
        tb.close()
    return {"best_val_f1": best_f1, "epochs": o["epochs"]}


def _maybe_tb(logs_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(str(logs_dir / "tb"))
    except Exception:
        return None


def _truncate_metrics(path: Path, start_epoch: int) -> None:
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return

    def keep(r: List[str]) -> bool:
        try:
            return int(r[0]) < start_epoch
        except (IndexError, ValueError):
            return False

    body = [r for r in rows[1:] if keep(r)]
    if len(body) == len(rows) - 1:
        return
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(rows[0])
        w.writerows(body)


# --------------------------------------------------------------------------- #
# Evaluation and Artifact Generation
# --------------------------------------------------------------------------- #
def evaluate_run(
    model: torch.nn.Module,
    cfg: dict,
    run_dir: str | Path,
    logits_fn: Callable,
    test_items: List[EvalItem],
    device: str = "cuda",
    tag: str = "",
    write_predictions: bool = True,
) -> dict:
    run_dir = Path(run_dir)
    pred_dir = run_dir / "predictions"
    if write_predictions:
        for sub in ("prob", "mask", "error_map"):
            (pred_dir / sub).mkdir(parents=True, exist_ok=True)
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(device).eval()
    fn = logits_fn(model)
    glob_acc = metricsmod.GlobalAccumulator()
    per_img = metricsmod.PerImageCollector(
        exclude_empty_gt=cfg["eval"].get("exclude_empty_gt_from_per_image", True)
    )
    thr = cfg["eval"].get("threshold", 0.5)

    for it in test_items:
        x1, x2, gt = it.load()
        prob = sliding_window_predict(
            fn,
            x1,
            x2,
            tile=cfg["data"]["tile"],
            stride=cfg["data"]["eval_stride"],
            device=device,
            amp=cfg["optim"]["amp"],
        )
        pred = (prob >= thr).astype(np.uint8)
        glob_acc.update(pred, gt)
        per_img.update(it.id, pred, gt)

        if write_predictions:
            Image.fromarray((np.clip(prob, 0, 1) * 255).round().astype(np.uint8)).save(
                pred_dir / "prob" / f"{it.id}.png"
            )
            Image.fromarray((pred * 255).astype(np.uint8)).save(
                pred_dir / "mask" / f"{it.id}.png"
            )
            Image.fromarray(error_map_rgb(pred, gt)).save(
                pred_dir / "error_map" / f"{it.id}.png"
            )

    global_scores = glob_acc.compute()
    summary = per_img.summary()
    suffix = f"_{tag}" if tag else ""
    out = {
        "global": global_scores,
        "per_image": summary,
        "run": cfg["run"],
        "threshold": thr,
    }

    with open(eval_dir / f"test_metrics{suffix}.json", "w") as f:
        json.dump(out, f, indent=2)

    _write_per_image_csv(eval_dir / f"per_image_scores{suffix}.csv", per_img.rows)

    print(
        f"[Evaluation{suffix}] {run_dir.name} -> "
        f"F1: {global_scores['F1']:.4f} | "
        f"IoU: {global_scores['IoU']:.4f} | "
        f"Precision: {global_scores['P']:.4f} | "
        f"Recall: {global_scores['R']:.4f} | "
        f"OA: {global_scores['OA']:.4f}"
    )
    return out


def _write_per_image_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    cols = ["id", "P", "R", "F1", "IoU", "OA", "Kappa", "tp", "fp", "fn", "tn", "empty_gt"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def count_params(model: torch.nn.Module) -> float:
    """Return total model parameters in Millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6
