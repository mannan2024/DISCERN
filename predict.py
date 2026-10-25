"""DISCERN Bitemporal Inference Script.

Performs change detection on individual image pairs or image directories.

Usage:
  # Single Pair Inference:
  python predict.py --checkpoint weights/levir_best.pt \
                    --t1 path/to/t1.png \
                    --t2 path/to/t2.png \
                    --out-dir ./output

  # Batch Directory Inference:
  python predict.py --checkpoint weights/levir_best.pt \
                    --t1-dir path/to/t1_folder \
                    --t2-dir path/to/t2_folder \
                    --out-dir ./output
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets.cd_dataset import norm_img
from models.discern import build_discern
from utils import checkpoint as ckpt_io
from utils import config as cfgmod
from utils.infer import sliding_window_predict
from utils.viz import CD_COLORS


def predict_pair(
    model: torch.nn.Module,
    t1_path: str | Path,
    t2_path: str | Path,
    out_dir: str | Path,
    tile: int = 256,
    stride: int = 256,
    threshold: float = 0.5,
    device: str = "cuda",
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(t1_path).stem

    im1 = Image.open(t1_path).convert("RGB")
    im2 = Image.open(t2_path).convert("RGB")

    x1 = torch.from_numpy(norm_img(im1)).permute(2, 0, 1).float()
    x2 = torch.from_numpy(norm_img(im2)).permute(2, 0, 1).float()

    logits_fn = lambda a, b: model(a, b)[0]
    prob = sliding_window_predict(
        logits_fn=logits_fn,
        x1=x1,
        x2=x2,
        tile=tile,
        stride=stride,
        device=device,
        amp=device.startswith("cuda"),
    )

    mask = (prob >= threshold).astype(np.uint8)

    # Save outputs
    prob_img = Image.fromarray((np.clip(prob, 0, 1) * 255).round().astype(np.uint8))
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))

    prob_img.save(out_dir / f"{stem}_prob.png")
    mask_img.save(out_dir / f"{stem}_mask.png")

    # Optional change overlay on T2
    t2_arr = np.asarray(im2).copy().astype(np.float32)
    t2_arr[mask > 0] = 0.4 * t2_arr[mask > 0] + 0.6 * np.array([230, 75, 53])
    Image.fromarray(t2_arr.astype(np.uint8)).save(out_dir / f"{stem}_overlay.png")

    print(f"[Done] Processed '{stem}': Change ratio = {mask.mean() * 100:.2f}% -> {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Run DISCERN inference on remote sensing imagery.")
    parser.add_argument("--checkpoint", required=True, help="Path to DISCERN checkpoint (.pt).")
    parser.add_argument("--t1", default=None, help="Path to pre-change image (T1).")
    parser.add_argument("--t2", default=None, help="Path to post-change image (T2).")
    parser.add_argument("--t1-dir", default=None, help="Directory containing pre-change images.")
    parser.add_argument("--t2-dir", default=None, help="Directory containing post-change images.")
    parser.add_argument("--out-dir", default="./predictions", help="Directory to save output masks and probabilities.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold in [0, 1].")
    parser.add_argument("--tile", type=int, default=256, help="Window size for sliding inference.")
    parser.add_argument("--stride", type=int, default=256, help="Stride step for sliding inference.")
    parser.add_argument("--device", default="cuda", help="Computation device (cuda/cpu).")
    args = parser.parse_args()

    device = args.device
    if not torch.cuda.is_available() and device.startswith("cuda"):
        print("[Notice] CUDA not detected. Falling back to CPU.")
        device = "cpu"

    cfg = cfgmod.build_config()
    print(f"[Init] Initializing DISCERN model...")
    model = build_discern(cfg)

    print(f"[Checkpoint] Loading weights from {args.checkpoint}...")
    ckpt_io.load_checkpoint(args.checkpoint, model, map_location=device, strict=True)
    model = model.to(device).eval()

    if args.t1 and args.t2:
        predict_pair(
            model=model,
            t1_path=args.t1,
            t2_path=args.t2,
            out_dir=args.out_dir,
            tile=args.tile,
            stride=args.stride,
            threshold=args.threshold,
            device=device,
        )
    elif args.t1_dir and args.t2_dir:
        t1_files = sorted(glob.glob(os.path.join(args.t1_dir, "*.*")))
        print(f"[Batch] Found {len(t1_files)} images in {args.t1_dir}...")
        for t1_p in t1_files:
            fname = os.path.basename(t1_p)
            t2_p = os.path.join(args.t2_dir, fname)
            if not os.path.exists(t2_p):
                continue
            predict_pair(
                model=model,
                t1_path=t1_p,
                t2_path=t2_p,
                out_dir=args.out_dir,
                tile=args.tile,
                stride=args.stride,
                threshold=args.threshold,
                device=device,
            )
    else:
        print("[Error] Please specify either (--t1 and --t2) or (--t1-dir and --t2-dir).")
        sys.exit(1)


if __name__ == "__main__":
    main()
