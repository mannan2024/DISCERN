"""DISCERN Training Objectives and Loss Functions.

Total Loss Formulation:
    L = L_seg(Dice + Focal)
        + lambda_bnd * L_bnd
        + lambda_inv * L_inv
        + lambda_rec * L_rec
        + lambda_dec * L_dec
        + lambda_flow * L_flow

Loss Terms:
    - L_seg: Combined Dice and Focal loss addressing extreme foreground-background class imbalance.
    - L_bnd: Weighted Binary Cross-Entropy on morphological boundary gradients to regularize contours.
    - L_inv: Mean Squared Error encouraging content representations to remain invariant to photometric jitter.
    - L_rec: L1 reconstruction error between original encoder features and reconstructed features.
    - L_dec: Statistical decorrelation penalty between content and nuisance channels.
    - L_flow: Smoothness / magnitude regularizer on estimated sub-pixel registration fields.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

DEFAULT_WEIGHTS: Dict[str, float] = {
    "bnd": 0.5,
    "inv": 0.5,
    "rec": 0.1,
    "dec": 0.01,
    "flow": 0.1,
}


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice Loss for binary segmentation."""
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(1, 2, 3)) + eps
    den = (p + target).sum(dim=(1, 2, 3)) + eps
    return (1.0 - num / den).mean()


def focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Focal Loss with class-balancing factor alpha and focusing parameter gamma."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = p * target + (1.0 - p) * (1.0 - target)
    w = alpha * target + (1.0 - alpha) * (1.0 - target)
    return (w * (1.0 - pt) ** gamma * ce).mean()


def seg_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    dice_eps: float = 1.0,
) -> torch.Tensor:
    """Joint Dice + Focal segmentation loss."""
    return dice_loss(logits, target, dice_eps) + focal_loss(logits, target, alpha, gamma)


def boundary_bce(logits: torch.Tensor, bnd_target: torch.Tensor) -> torch.Tensor:
    """Frequency-balanced Binary Cross-Entropy for boundary contours."""
    pos = bnd_target.mean().clamp(1e-4, 1.0 - 1e-4)
    w = torch.where(bnd_target > 0.5, (1.0 - pos) / pos, torch.ones_like(bnd_target))
    return F.binary_cross_entropy_with_logits(logits, bnd_target, weight=w)


def recon_loss(
    R_list: List[Optional[torch.Tensor]], F_list: List[torch.Tensor]
) -> Optional[torch.Tensor]:
    """L1 reconstruction loss between reconstructed features R and target features F."""
    pairs = [(r, f) for r, f in zip(R_list, F_list) if r is not None]
    if not pairs:
        return None
    return sum(F.l1_loss(r, f) for r, f in pairs) / len(pairs)


def invariance_loss(
    C_list: List[torch.Tensor], Ca_list: List[torch.Tensor]
) -> torch.Tensor:
    """MSE invariance loss between original and augmented content representations."""
    return sum(F.mse_loss(c, ca) for c, ca in zip(C_list, Ca_list)) / len(C_list)


def decorrelation_loss(
    C_list: List[torch.Tensor], N_list: List[Optional[torch.Tensor]]
) -> Optional[torch.Tensor]:
    """Frobenius-norm cross-correlation penalty encouraging orthogonality between C and N."""
    pairs = [(c, n) for c, n in zip(C_list, N_list) if n is not None]
    if not pairs:
        return None
    tot = 0.0
    for c, n in pairs:
        c_pooled = c.mean(dim=(2, 3))
        n_pooled = n.mean(dim=(2, 3))
        cv = F.normalize(c_pooled - c_pooled.mean(dim=0, keepdim=True), dim=0)
        nv = F.normalize(n_pooled - n_pooled.mean(dim=0, keepdim=True), dim=0)
        corr = cv.t() @ nv
        tot = tot + (corr ** 2).mean()
    return tot / len(pairs)


def flow_smooth(flows: List[torch.Tensor]) -> Optional[torch.Tensor]:
    """L2 magnitude penalty encouraging minimal displacement fields."""
    if not flows:
        return None
    return sum((fl ** 2).mean() for fl in flows) / len(flows)


def total_loss(
    change: torch.Tensor,
    boundary: Optional[torch.Tensor],
    aux: Dict[str, Any],
    y: torch.Tensor,
    ybnd: torch.Tensor,
    weights: Optional[Dict[str, float]] = None,
    focal: Optional[Dict[str, float]] = None,
    dice_eps: float = 1.0,
    use_boundary: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute the total weighted DISCERN training objective.

    Terms automatically gate based on presence in `aux`, ensuring seamless
    compatibility with any ablation or configuration.
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    fa = (focal or {}).get("alpha", 0.25)
    fg = (focal or {}).get("gamma", 2.0)

    L = seg_loss(change, y, fa, fg, dice_eps)
    logs: Dict[str, float] = {"seg": float(L.detach())}

    if use_boundary and boundary is not None:
        Lb = boundary_bce(boundary, ybnd)
        L = L + w["bnd"] * Lb
        logs["bnd"] = float(Lb.detach())

    Lr = None
    if "R1" in aux and "R2" in aux:
        r1 = recon_loss(aux["R1"], aux["F1"])
        r2 = recon_loss(aux["R2"], aux["F2"])
        if r1 is not None and r2 is not None:
            Lr = r1 + r2
    if Lr is not None:
        L = L + w["rec"] * Lr
        logs["rec"] = float(Lr.detach())

    Li = None
    if "C1a" in aux and "C2a" in aux:
        Li = invariance_loss(aux["C1"], aux["C1a"]) + invariance_loss(aux["C2"], aux["C2a"])
    if Li is not None:
        L = L + w["inv"] * Li
        logs["inv"] = float(Li.detach())

    Ld = None
    if "N1" in aux and "N2" in aux:
        d1 = decorrelation_loss(aux["C1"], aux["N1"])
        d2 = decorrelation_loss(aux["C2"], aux["N2"])
        if d1 is not None and d2 is not None:
            Ld = d1 + d2
    if Ld is not None:
        L = L + w["dec"] * Ld
        logs["dec"] = float(Ld.detach())

    Lf = flow_smooth(aux.get("flows", []))
    if Lf is not None:
        L = L + w["flow"] * Lf
        logs["flow"] = float(Lf.detach())

    logs["total"] = float(L.detach())
    return L, logs
