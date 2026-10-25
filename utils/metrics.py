"""Metrics calculation and evaluation accumulators for change detection."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


def _counts(pred: np.ndarray, gt: np.ndarray) -> Tuple[int, int, int, int]:
    pred = (np.asarray(pred) > 0).astype(np.int64)
    gt = (np.asarray(gt) > 0).astype(np.int64)
    tp = int(((pred == 1) & (gt == 1)).sum())
    fp = int(((pred == 1) & (gt == 0)).sum())
    fn = int(((pred == 0) & (gt == 1)).sum())
    tn = int(((pred == 0) & (gt == 0)).sum())
    return tp, fp, fn, tn


def scores_from_counts(
    tp: int, fp: int, fn: int, tn: int, eps: float = 1e-9
) -> Dict[str, float]:
    """Calculate Precision, Recall, F1, IoU, mIoU, OA, and Cohen's Kappa from confusion counts."""
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    iou = tp / (tp + fp + fn + eps)                 # Change-class IoU
    iou_nc = tn / (tn + fp + fn + eps)              # No-change-class IoU
    miou = 0.5 * (iou + iou_nc)                     # Mean IoU over both classes
    total = tp + fp + fn + tn + eps
    oa = (tp + tn) / total
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (total ** 2)
    kappa = (oa - pe) / (1.0 - pe + eps)
    return {
        "P": float(prec),
        "R": float(rec),
        "F1": float(f1),
        "IoU": float(iou),
        "IoU_nc": float(iou_nc),
        "mIoU": float(miou),
        "OA": float(oa),
        "Kappa": float(kappa),
    }


def _boundary_region(mask: np.ndarray, dilation_ratio: float = 0.02) -> np.ndarray:
    m = (np.asarray(mask) > 0)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    h, w = m.shape
    d = max(1, int(round(dilation_ratio * np.sqrt(h * h + w * w))))
    try:
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(m)
        return m & (dist <= d)
    except Exception:
        gy, gx = np.gradient(m.astype(np.float32))
        return (np.abs(gy) + np.abs(gx)) > 0


def boundary_iou(
    pred: np.ndarray,
    gt: np.ndarray,
    dilation_ratio: float = 0.02,
    eps: float = 1e-9,
) -> float:
    """Compute Boundary IoU for change mask contours."""
    pb = _boundary_region(pred, dilation_ratio)
    gb = _boundary_region(gt, dilation_ratio)
    if not pb.any() and not gb.any():
        return 1.0
    inter = float((pb & gb).sum())
    union = float((pb | gb).sum())
    return inter / (union + eps)


def per_image_score(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    tp, fp, fn, tn = _counts(pred, gt)
    s = scores_from_counts(tp, fp, fn, tn)
    s.update(tp=tp, fp=fp, fn=fn, tn=tn)
    return s


@dataclass
class GlobalAccumulator:
    """Accumulates confusion counts globally across all test set tiles."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def update(self, pred: np.ndarray, gt: np.ndarray) -> None:
        tp, fp, fn, tn = _counts(pred, gt)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.tn += tn

    def compute(self) -> Dict[str, float]:
        return scores_from_counts(self.tp, self.fp, self.fn, self.tn)


@dataclass
class PerImageCollector:
    """Collects per-image scores with explicit tracking of empty-ground-truth pairs."""

    exclude_empty_gt: bool = True
    rows: List[dict] = field(default_factory=list)
    n_excluded: int = 0
    empty_gt_total: int = 0
    empty_gt_false_alarm: int = 0

    def update(self, image_id: str, pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
        gt_bin = (np.asarray(gt) > 0)
        pred_bin = (np.asarray(pred) > 0)
        s = per_image_score(pred_bin, gt_bin)
        row = {"id": image_id, **s}
        empty = not gt_bin.any()
        if empty:
            self.empty_gt_total += 1
            if pred_bin.any():
                self.empty_gt_false_alarm += 1
            row["empty_gt"] = 1
            if self.exclude_empty_gt:
                self.n_excluded += 1
        else:
            row["empty_gt"] = 0
        self.rows.append(row)
        return s

    def valid_rows(self) -> List[dict]:
        if not self.exclude_empty_gt:
            return self.rows
        return [r for r in self.rows if not r.get("empty_gt", 0)]

    def summary(self) -> Dict[str, float]:
        vr = self.valid_rows()
        out: Dict[str, float] = {}
        for k in ("P", "R", "F1", "IoU", "OA", "Kappa"):
            vals = [r[k] for r in vr]
            out[f"mean_{k}"] = float(np.mean(vals)) if vals else 0.0
            out[f"std_{k}"] = float(np.std(vals)) if vals else 0.0
        out["n_images"] = len(self.rows)
        out["n_valid"] = len(vr)
        out["n_excluded"] = self.n_excluded
        out["empty_gt_total"] = self.empty_gt_total
        out["empty_gt_false_alarm_rate"] = (
            self.empty_gt_false_alarm / self.empty_gt_total if self.empty_gt_total else 0.0
        )
        return out


def confusion_percent(tp: int, fp: int, fn: int, tn: int) -> np.ndarray:
    """Row-normalized 2x2 confusion matrix [[TN, FP], [FN, TP]] in percent."""
    row0 = tn + fp + 1e-9
    row1 = fn + tp + 1e-9
    return np.array([[tn / row0, fp / row0], [fn / row1, tp / row1]]) * 100.0
