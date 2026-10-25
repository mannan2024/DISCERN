"""DISCERN: Disentangled Siamese Cross-Scale Representation Network.

Architecture:
  - Siamese hierarchical encoder (e.g. MiT-B1 / ResNet34) extracting 4-stage feature maps.
  - Per-scale Temporal Feature Disentangler (TFD) factoring representations into:
      * Content features (C): semantic land-cover properties
      * Nuisance features (N): environmental variations (illumination, seasonal shifts)
      * Reconstruction (R): verifying information completeness from C and N.
  - Cross-Temporal Local Alignment (CTLA): learned sub-pixel displacement fields.
  - Multi-scale Change Embedding fusing C1, C2_aligned, and absolute difference |C1 - C2_aligned|.
  - SegFormer-style MLP Decoder with dual heads:
      * Change Head (binary change segmentation)
      * Boundary Head (edge/contour regularization)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Backbone Encoders
# --------------------------------------------------------------------------- #
class _TimmWrap(nn.Module):
    """Wrapper around timm models with `features_only=True`."""

    def __init__(self, body: nn.Module):
        super().__init__()
        self.body = body
        self.channels = list(body.feature_info.channels())

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return list(self.body(x))


class _SmpWrap(nn.Module):
    """Wrapper around segmentation_models_pytorch encoders returning last 4 scales."""

    def __init__(self, enc: nn.Module):
        super().__init__()
        self.enc = enc
        self.channels = list(enc.out_channels[-4:])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats = self.enc(x)
        return list(feats[-4:])


def build_encoder(name: str, pretrained: bool = True, out_indices: Tuple[int, ...] = (0, 1, 2, 3)) -> nn.Module:
    """Build multi-scale visual encoder with automatic library resolution.

    Resolution strategy:
      1. Timm `features_only` (e.g., resnet34, convnext)
      2. Segmentation Models PyTorch (e.g., mit_b0 through mit_b5)
      3. Guaranteed fallback: Timm `resnet34`
    """
    out_indices = tuple(out_indices)

    # 1. Try timm
    try:
        import timm
        body = timm.create_model(
            name,
            features_only=True,
            pretrained=pretrained,
            out_indices=out_indices,
        )
        return _TimmWrap(body)
    except Exception:
        pass

    # 2. Try segmentation_models_pytorch
    try:
        import segmentation_models_pytorch as smp
        weights = "imagenet" if pretrained else None
        try:
            enc = smp.encoders.get_encoder(name, in_channels=3, depth=5, weights=weights)
        except Exception:
            enc = smp.encoders.get_encoder(name, in_channels=3, depth=5, weights=None)
        return _SmpWrap(enc)
    except Exception:
        pass

    # 3. Guaranteed fallback
    import timm
    fallback_indices = (1, 2, 3, 4) if out_indices == (0, 1, 2, 3) else out_indices
    body = timm.create_model(
        "resnet34",
        features_only=True,
        pretrained=pretrained,
        out_indices=fallback_indices,
    )
    return _TimmWrap(body)


# --------------------------------------------------------------------------- #
# Building Blocks
# --------------------------------------------------------------------------- #
def conv_bn_relu(cin: int, cout: int, k: int = 3, s: int = 1) -> nn.Sequential:
    """Standard Convolution-BatchNorm-ReLU block."""
    p = k // 2
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, p, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Disentangler(nn.Module):
    """Temporal Feature Disentangler (TFD).

    Splits input feature F into:
      - Content code C (semantic geometry and land cover)
      - Nuisance code N (temporal nuisance like illumination / phenology)
    and reconstructs F from [C, N] via a 1x1 projection.
    """

    def __init__(self, cin: int, cc: int, cn: int):
        super().__init__()
        self.to_c = nn.Sequential(conv_bn_relu(cin, cc), conv_bn_relu(cc, cc))
        self.to_n = nn.Sequential(conv_bn_relu(cin, cn), conv_bn_relu(cn, cn))
        self.recon = nn.Conv2d(cc + cn, cin, 1)

    def forward(
        self, f: torch.Tensor, content_only: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        c = self.to_c(f)
        if content_only:
            return c, None, None
        n = self.to_n(f)
        r = self.recon(torch.cat([c, n], dim=1))
        return c, n, r


def warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Warp feature map `x` with dense 2D pixel offset field `flow` (dx, dy).

    Args:
        x: (B, C, H, W) feature map.
        flow: (B, 2, H, W) displacement field in pixel coordinates.

    Returns:
        Warped feature map (B, C, H, W) sampled with bilinear interpolation.
    """
    B, _, H, W = x.shape
    ys, xs = torch.meshgrid(
        torch.arange(H, device=x.device),
        torch.arange(W, device=x.device),
        indexing="ij",
    )
    base = torch.stack([xs, ys], dim=0).float().unsqueeze(0)  # (1, 2, H, W)
    grid = base + flow
    grid_x = 2 * grid[:, 0] / max(W - 1, 1) - 1
    grid_y = 2 * grid[:, 1] / max(H - 1, 1) - 1
    g = torch.stack([grid_x, grid_y], dim=-1)  # (B, H, W, 2)
    return F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=True)


class LocalAlign(nn.Module):
    """Cross-Temporal Local Alignment (CTLA) module.

    Estimates residual registration offsets between bi-temporal features
    to mitigate co-registration misalignments.
    """

    def __init__(self, cc: int, max_off: float = 3.0):
        super().__init__()
        self.max_off = max_off
        self.head = nn.Sequential(
            conv_bn_relu(2 * cc, cc),
            nn.Conv2d(cc, 2, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, c1: torch.Tensor, c2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        flow = self.max_off * torch.tanh(self.head(torch.cat([c1, c2], dim=1)))
        return warp(c2, flow), flow


class ChangeEmbed(nn.Module):
    """Change embedding fusion block: concatenates [c1, c2a, |c1 - c2a|]."""

    def __init__(self, cc: int, cout: int):
        super().__init__()
        self.fuse = conv_bn_relu(3 * cc, cout)

    def forward(self, c1: torch.Tensor, c2a: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(c1 - c2a)
        return self.fuse(torch.cat([c1, c2a, diff], dim=1))


class MLPDecoder(nn.Module):
    """Multi-Scale MLP Decoder with dual Change and Boundary output heads."""

    def __init__(self, embed_chs: List[int], dim: int = 128):
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(c, dim, 1) for c in embed_chs])
        self.fuse = conv_bn_relu(dim * len(embed_chs), dim)
        self.change = nn.Conv2d(dim, 1, 1)
        self.boundary = nn.Conv2d(dim, 1, 1)

    def forward(
        self, embeds: List[torch.Tensor], out_size: Tuple[int, int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ref = embeds[0].shape[-2:]
        ups = [
            F.interpolate(p(e), size=ref, mode="bilinear", align_corners=False)
            for p, e in zip(self.proj, embeds)
        ]
        x = self.fuse(torch.cat(ups, dim=1))
        ch = F.interpolate(self.change(x), size=out_size, mode="bilinear", align_corners=False)
        bd = F.interpolate(self.boundary(x), size=out_size, mode="bilinear", align_corners=False)
        return ch, bd


# --------------------------------------------------------------------------- #
# Full DISCERN Model
# --------------------------------------------------------------------------- #
class DISCERN(nn.Module):
    """Disentangled Siamese Cross-Scale Representation Network (DISCERN)."""

    def __init__(
        self,
        backbone: str = "mit_b1",
        pretrained: bool = True,
        out_indices: Tuple[int, ...] = (0, 1, 2, 3),
        content_ratio: float = 0.75,
        embed_dim: int = 128,
        dec_dim: int = 128,
        use_tfd: bool = True,
        use_align: bool = True,
        align_scales: Tuple[int, ...] = (2, 3),
        max_off: float = 3.0,
        **_ignored: Any,
    ):
        super().__init__()
        self.enc = build_encoder(backbone, pretrained, out_indices)
        chs = self.enc.channels

        self.use_tfd = use_tfd
        self.dis = nn.ModuleList()
        self.cc: List[int] = []

        for c in chs:
            cc = max(16, int(round(c * content_ratio)))
            cn = max(8, c - cc)
            if use_tfd:
                self.cc.append(cc)
                self.dis.append(Disentangler(c, cc, cn))
            else:
                self.cc.append(c)

        self.use_align = use_align
        self.align_scales = set(int(i) for i in align_scales)
        self.align = (
            nn.ModuleDict(
                {str(i): LocalAlign(self.cc[i], max_off) for i in self.align_scales}
            )
            if use_align
            else None
        )

        self.embed = nn.ModuleList([ChangeEmbed(cc, embed_dim) for cc in self.cc])
        self.dec = MLPDecoder([embed_dim] * len(chs), dec_dim)

    def content(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extract content-only features for photometric invariance objective."""
        feats = self.enc(x)
        if self.use_tfd:
            return [self.dis[i](f, content_only=True)[0] for i, f in enumerate(feats)]
        return feats

    def _align_pair(
        self, i: int, c1: torch.Tensor, c2: torch.Tensor, flows: List[torch.Tensor]
    ) -> torch.Tensor:
        if self.use_align and i in self.align_scales and self.align is not None:
            c2a, fl = self.align[str(i)](c1, c2)
            flows.append(fl)
            return c2a
        return c2

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        x1a: Optional[torch.Tensor] = None,
        x2a: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Forward pass of DISCERN.

        Args:
            x1: Pre-change image (B, 3, H, W).
            x2: Post-change image (B, 3, H, W).
            x1a: (Optional) Photometrically perturbed x1 for invariance loss.
            x2a: (Optional) Photometrically perturbed x2 for invariance loss.

        Returns:
            change: Predicted change logits (B, 1, H, W).
            boundary: Predicted boundary logits (B, 1, H, W).
            aux: Auxiliary dictionary of intermediate representations and flows.
        """
        out_size = x1.shape[-2:]
        F1, F2 = self.enc(x1), self.enc(x2)
        C1, C2, N1, N2, R1, R2, embeds, flows = [], [], [], [], [], [], [], []

        for i in range(len(F1)):
            if self.use_tfd:
                c1, n1, r1 = self.dis[i](F1[i])
                c2, n2, r2 = self.dis[i](F2[i])
            else:
                c1, n1, r1 = F1[i], None, None
                c2, n2, r2 = F2[i], None, None

            c2a = self._align_pair(i, c1, c2, flows)
            embeds.append(self.embed[i](c1, c2a))

            C1.append(c1)
            C2.append(c2)
            N1.append(n1)
            N2.append(n2)
            R1.append(r1)
            R2.append(r2)

        change, boundary = self.dec(embeds, out_size)
        aux: Dict[str, Any] = {
            "C1": C1,
            "C2": C2,
            "N1": N1,
            "N2": N2,
            "R1": R1,
            "R2": R2,
            "F1": F1,
            "F2": F2,
            "flows": flows,
        }

        if x1a is not None and x2a is not None:
            aux["C1a"], aux["C2a"] = self.content(x1a), self.content(x2a)

        return change, boundary, aux

    @torch.no_grad()
    def encode_codes(
        self, x: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[Optional[torch.Tensor]]]:
        """Extract multi-scale (content, nuisance) codes."""
        feats = self.enc(x)
        cs, ns = [], []
        for i, f in enumerate(feats):
            if self.use_tfd:
                c, n, _ = self.dis[i](f)
            else:
                c, n = f, None
            cs.append(c)
            ns.append(n)
        return cs, ns

    def decode_from_codes(
        self, C_list: List[torch.Tensor], N_list: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        """Reconstruct encoder feature maps from content and nuisance codes."""
        if not self.use_tfd:
            raise RuntimeError("decode_from_codes requires TFD to be enabled.")
        return [
            self.dis[i].recon(torch.cat([C_list[i], N_list[i]], dim=1))
            for i in range(len(C_list))
        ]


def build_discern(cfg: dict) -> DISCERN:
    """Build DISCERN instance from a resolved config dictionary."""
    m = cfg["model"]
    return DISCERN(
        backbone=m.get("backbone", "mit_b1"),
        pretrained=m.get("pretrained", True),
        out_indices=tuple(m.get("out_indices", (0, 1, 2, 3))),
        content_ratio=m.get("content_ratio", 0.75),
        embed_dim=m.get("embed_dim", 128),
        dec_dim=m.get("dec_dim", 128),
        use_tfd=m.get("use_tfd", True),
        use_align=m.get("use_align", True),
        align_scales=tuple(m.get("align_scales", (2, 3))),
        max_off=m.get("max_off", 3.0),
    )
