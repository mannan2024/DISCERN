"""DISCERN Evaluation Script.

Evaluates a saved checkpoint on a benchmark test split using full-canvas sliding-window inference.

Usage:
  python eval.py --checkpoint experiments/levir_seed42/checkpoints/best.pt \
                 --dataset levir \
                 --data-root /path/to/datasets \
                 --out-dir ./eval_output
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets.cd_dataset import eval_items, get_triples
from models.discern import build_discern
from utils import checkpoint as ckpt_io
from utils import config as cfgmod
from utils import engine
from utils import viz


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained DISCERN checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint (.pt).")
    parser.add_argument("--dataset", required=True, choices=cfgmod.DATASETS, help="Evaluation dataset.")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Dataset split to evaluate.")
    parser.add_argument("--data-root", default=cfgmod.DEFAULT_DATA_ROOT, help="Datasets root directory.")
    parser.add_argument("--cache", default="./data_cache", help="Cache directory.")
    parser.add_argument("--out-dir", default="./eval_results", help="Directory to save evaluation artifacts.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Change probability decision threshold.")
    parser.add_argument("--tile", type=int, default=256, help="Sliding window patch size.")
    parser.add_argument("--stride", type=int, default=256, help="Sliding window stride.")
    parser.add_argument("--device", default="cuda", help="Execution device (cuda/cpu).")
    parser.add_argument("--no-save-preds", action="store_true", help="Do not write prediction masks to disk.")
    args = parser.parse_args()

    device = args.device
    if not torch.cuda.is_available() and device.startswith("cuda"):
        print("[Notice] CUDA not detected. Falling back to CPU.")
        device = "cpu"

    cfg = cfgmod.build_config({
        "run": {"dataset": args.dataset},
        "data": {"root": args.data_root, "cache": args.cache, "tile": args.tile, "eval_stride": args.stride},
        "eval": {"threshold": args.threshold},
        "optim": {"amp": device.startswith("cuda")},
    })

    print(f"[Init] Building DISCERN model for {args.dataset.upper()}...")
    model = build_discern(cfg)

    print(f"[Load] Loading checkpoint from {args.checkpoint}...")
    ckpt_io.load_checkpoint(args.checkpoint, model, map_location=device, strict=True)
    model = model.to(device).eval()

    triples = get_triples(args.dataset, args.data_root, args.cache, args.split, qa=False)
    test_items = eval_items(triples)
    print(f"[Data] Found {len(test_items)} evaluation pairs in '{args.split}' split.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def discern_logits(m):
        return lambda a, b: m(a, b)[0]

    eval_results = engine.evaluate_run(
        model=model,
        cfg=cfg,
        run_dir=out_dir,
        logits_fn=discern_logits,
        test_items=test_items,
        device=device,
        write_predictions=not args.no_save_preds,
    )

    print("\n" + "=" * 60)
    print(f"EVALUATION SUMMARY ({args.dataset.upper()} - {args.split.upper()}):")
    print("=" * 60)
    g = eval_results["global"]
    print(f"  F1 Score:    {g['F1'] * 100:.2f}%")
    print(f"  IoU:         {g['IoU'] * 100:.2f}%")
    print(f"  Precision:   {g['P'] * 100:.2f}%")
    print(f"  Recall:      {g['R'] * 100:.2f}%")
    print(f"  Overall Acc: {g['OA'] * 100:.2f}%")
    print(f"  Kappa:       {g['Kappa']:.4f}")
    print("=" * 60)
    print(f"Detailed metrics saved to: {out_dir / 'eval' / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
