"""Sliding-window inference engine for arbitrarily large bitemporal imagery."""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch


@torch.no_grad()
def sliding_window_predict(
    logits_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x1: torch.Tensor,
    x2: torch.Tensor,
    tile: int = 256,
    stride: int = 256,
    device: str = "cuda",
    amp: bool = True,
    batch: int = 8,
) -> np.ndarray:
    """Run tile-based sliding window inference and return full-resolution probability map.

    Args:
        logits_fn: Callable mapping (x1_tile, x2_tile) -> logits tensor (B, 1, H, W).
        x1: Pre-change image tensor (3, H, W), ImageNet-normalized.
        x2: Post-change image tensor (3, H, W), ImageNet-normalized.
        tile: Sliding window patch size (default: 256).
        stride: Step stride between patches (default: 256).
        device: Device to evaluate on ('cuda' or 'cpu').
        amp: Whether to use Automatic Mixed Precision.
        batch: Number of patches processed per forward step.

    Returns:
        prob: Full canvas float32 probability array in [0, 1] of shape (H, W).
    """
    assert x1.shape == x2.shape, f"Image dimensions must match: {x1.shape} vs {x2.shape}"
    _, H, W = x1.shape

    pad_h = (tile - H % tile) % tile if H % tile else 0
    pad_w = (tile - W % tile) % tile if W % tile else 0

    if pad_h or pad_w:
        x1 = torch.nn.functional.pad(x1, (0, pad_w, 0, pad_h), mode="reflect")
        x2 = torch.nn.functional.pad(x2, (0, pad_w, 0, pad_h), mode="reflect")
    _, Hp, Wp = x1.shape

    prob = np.zeros((Hp, Wp), dtype=np.float32)
    count = np.zeros((Hp, Wp), dtype=np.float32)

    use_amp = amp and device.startswith("cuda")
    autocast = torch.autocast(device_type="cuda", enabled=use_amp)

    corners = [
        (top, left)
        for top in range(0, Hp - tile + 1, stride)
        for left in range(0, Wp - tile + 1, stride)
    ]

    for i in range(0, len(corners), max(1, batch)):
        chunk = corners[i : i + max(1, batch)]
        t1 = torch.stack([x1[:, t : t + tile, l : l + tile] for t, l in chunk]).to(device)
        t2 = torch.stack([x2[:, t : t + tile, l : l + tile] for t, l in chunk]).to(device)

        with autocast:
            logit = logits_fn(t1, t2)

        p = torch.sigmoid(logit.float())[:, 0].cpu().numpy()
        for j, (top, left) in enumerate(chunk):
            prob[top : top + tile, left : left + tile] += p[j]
            count[top : top + tile, left : left + tile] += 1.0

    count[count == 0] = 1.0
    prob /= count
    return prob[:H, :W]
