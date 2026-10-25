"""Springer-Nature (NPG) publication visualization system and figure generation."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Springer-Nature / NPG Color Palette
NPG = [
    "#E64B35",  # Accent / Ours (Red)
    "#4DBBD5",  # Cyan
    "#00A087",  # Green
    "#3C5488",  # Navy
    "#F39B7F",  # Orange
    "#8491B4",  # Slate
    "#91D1C2",  # Mint
    "#DC0000",  # Dark Red
    "#7E6148",  # Brown
    "#B09C85",  # Sand
]
ACCENT = "#E64B35"
CD_COLORS = {"TP": "#FFFFFF", "TN": "#000000", "FP": "#E64B35", "FN": "#4DBBD5"}
SEQ_CMAP = "viridis"
RASTER_DPI = 900
MM = 1 / 25.4


def set_style() -> None:
    """Set global Matplotlib publication styling."""
    mpl.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": RASTER_DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "image.cmap": SEQ_CMAP,
        "figure.constrained_layout.use": True,
    })
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=NPG)


def error_map_rgb(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Generate RGB error visualization: TP (white), TN (black), FP (red), FN (blue)."""
    p = (np.asarray(pred) > 0)
    g = (np.asarray(gt) > 0)
    rgb = np.zeros((*g.shape, 3), dtype=np.uint8)
    rgb[p & g] = (255, 255, 255)          # TP: True Positive (White)
    rgb[(~p) & (~g)] = (0, 0, 0)          # TN: True Negative (Black)
    rgb[p & (~g)] = (230, 75, 53)         # FP: False Alarm (Red #E64B35)
    rgb[(~p) & g] = (77, 187, 213)        # FN: Missed Change (Cyan #4DBBD5)
    return rgb


def panel_label(ax: mpl.axes.Axes, letter: str) -> mpl.axes.Axes:
    ax.text(
        -0.02,
        1.04,
        f"({letter})",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="black",
    )
    return ax


def save_fig(fig: mpl.figure.Figure, stem: str | Path, formats: tuple = ("png", "svg", "pdf")) -> None:
    """Save figure in high-res raster (900 DPI PNG) and vector (SVG, PDF) formats."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        dpi = RASTER_DPI if ext == "png" else None
        fig.savefig(f"{stem}.{ext}", dpi=dpi)
    plt.close(fig)


def _read_metrics_csv(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fig_training_dynamics(run_dir: Path, fig_dir: Path, name: str) -> None:
    rows = _read_metrics_csv(run_dir / "logs" / "metrics.csv")
    if not rows:
        return
    ep = [int(r["epoch"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    f1 = [float(r["val_f1"]) for r in rows]

    fig, ax1 = plt.subplots(figsize=(89 * MM, 62 * MM))
    ax1.plot(ep, loss, color=NPG[3], label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_yscale("log")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(ep, f1, color=ACCENT, label="Val F1")
    ax2.set_ylabel("Validation F1")
    ax2.set_ylim(0, 1)

    panel_label(ax1, "a")
    fig.legend(loc="lower right", bbox_to_anchor=(0.97, 0.15))
    save_fig(fig, fig_dir / f"{name}_training_dynamics")


def fig_confusion(run_dir: Path, fig_dir: Path, name: str) -> None:
    rows = _read_metrics_csv(run_dir / "eval" / "per_image_scores.csv")
    if not rows:
        return
    tp = sum(float(r.get("tp", 0)) for r in rows)
    fp = sum(float(r.get("fp", 0)) for r in rows)
    fn = sum(float(r.get("fn", 0)) for r in rows)
    tn = sum(float(r.get("tn", 0)) for r in rows)

    from .metrics import confusion_percent
    cm = confusion_percent(int(tp), int(fp), int(fn), int(tn))

    fig, ax = plt.subplots(figsize=(70 * MM, 66 * MM))
    im = ax.imshow(cm, cmap=SEQ_CMAP, vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:.1f}%",
                ha="center",
                va="center",
                color="white" if cm[i, j] < 50 else "black",
                fontsize=8,
            )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Change", "Change"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["No Change", "Change"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row %")
    save_fig(fig, fig_dir / f"{name}_confusion")


def fig_metrics_bar(run_dir: Path, fig_dir: Path, name: str) -> None:
    mf = run_dir / "eval" / "test_metrics.json"
    if not mf.exists():
        return
    g = json.loads(mf.read_text())["global"]
    keys = ["P", "R", "F1", "IoU"]
    vals = [g[k] for k in keys]

    fig, ax = plt.subplots(figsize=(70 * MM, 60 * MM))
    ax.bar(keys, vals, color=[NPG[3], NPG[1], ACCENT, NPG[2]])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=6)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    panel_label(ax, "a")
    save_fig(fig, fig_dir / f"{name}_metrics")


def make_run_figures(run_dir: str | Path) -> None:
    """Generate full suite of per-run analytical figures."""
    set_style()
    run_dir = Path(run_dir)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    name = run_dir.name

    try:
        fig_training_dynamics(run_dir, fig_dir, name)
        fig_confusion(run_dir, fig_dir, name)
        fig_metrics_bar(run_dir, fig_dir, name)
    except Exception as e:
        print(f"[Viz] Figure generation warning for {name}: {e}")
