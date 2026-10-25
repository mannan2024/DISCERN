"""Quick sanity demo verifying DISCERN installation, forward pass, and loss computation.

Executes without requiring any dataset files or external checkpoints.

Usage:
  python demo/quick_demo.py
"""
from __future__ import annotations

import os
import sys
import time
import torch

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.discern import build_discern
from models.losses import total_loss
from utils import config as cfgmod
from utils.engine import count_params
from utils.infer import sliding_window_predict


def main():
    print("=" * 70)
    print("  DISCERN Quick Sanity Verification Demo")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Target device: {device}")

    # Build canonical configuration
    cfg = cfgmod.build_config({
        "model": {
            "backbone": "resnet34",  # Use resnet34 for instantaneous offline testing
            "pretrained": False,
        }
    })

    print("[*] Instantiating DISCERN architecture...")
    model = build_discern(cfg).to(device)
    params_m = count_params(model)
    print(f"[+] Model instantiated successfully: {params_m:.2f}M parameters.")

    # Create synthetic bitemporal batch (B=2, C=3, H=256, W=256)
    B, H, W = 2, 256, 256
    x1 = torch.randn(B, 3, H, W, device=device)
    x2 = torch.randn(B, 3, H, W, device=device)
    x1a = torch.randn(B, 3, H, W, device=device)
    x2a = torch.randn(B, 3, H, W, device=device)

    y = torch.randint(0, 2, (B, 1, H, W), device=device).float()
    ybnd = torch.randint(0, 2, (B, 1, H, W), device=device).float()

    print(f"[*] Running forward pass with batch size {B}...")
    t0 = time.time()
    change, boundary, aux = model(x1, x2, x1a, x2a)
    elapsed = time.time() - t0

    print(f"[+] Forward pass completed in {elapsed * 1000:.1f}ms.")
    print(f"    - Change output shape:   {tuple(change.shape)}")
    print(f"    - Boundary output shape: {tuple(boundary.shape)}")
    print(f"    - Auxiliary keys:        {list(aux.keys())}")
    print(f"    - Alignment flows count: {len(aux['flows'])}")

    print("[*] Computing composite multi-task objective...")
    loss, logdict = total_loss(
        change=change,
        boundary=boundary,
        aux=aux,
        y=y,
        ybnd=ybnd,
        weights=cfg["loss"]["weights"],
        focal=cfg["loss"]["focal"],
        dice_eps=cfg["loss"]["dice_eps"],
        use_boundary=True,
    )

    print(f"[+] Total loss: {loss.item():.4f}")
    for k, v in logdict.items():
        if k != "total":
            print(f"    - L_{k:4s}: {v:.4f}")

    print("[*] Running backward gradient pass...")
    loss.backward()
    print("[+] Backward gradient pass successful.")

    print("[*] Testing sliding-window inference on 512x512 mock image...")
    logits_fn = lambda a, b: model(a, b)[0]
    mock_t1 = torch.randn(3, 512, 512)
    mock_t2 = torch.randn(3, 512, 512)

    prob = sliding_window_predict(
        logits_fn=logits_fn,
        x1=mock_t1,
        x2=mock_t2,
        tile=256,
        stride=256,
        device=device,
        amp=False,
    )
    print(f"[+] Sliding-window output shape: {prob.shape}, range: [{prob.min():.3f}, {prob.max():.3f}]")

    print("\n" + "=" * 70)
    print("  [SUCCESS] All DISCERN modules and pipelines verified operational!")
    print("=" * 70)


if __name__ == "__main__":
    main()
