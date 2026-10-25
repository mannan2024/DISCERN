"""Datasets, virtual 256-tile indices, and PyTorch loaders for DISCERN.

Key Dataset Invariants:
  1. Universal Binarization: All change masks are strictly binarized using `> 0`
     (never assuming 255 or dividing by 255, preserving format interoperability).
  2. WHU Ground Truth: WHU change GT is resolved from the whole change raster
     using `whu_prep.py` with the automated QA gate.
  3. DSIFN Float Support: Test masks in DSIFN stored as float .tif are handled natively.
  4. Virtual 256 Tiles: Training creates virtual 256x256 crop slices without duplicating
     physical image files, ensuring deterministic epoch step counts.
  5. Evaluation Unit: Native full images are evaluated with sliding-window inference and stitched.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import whu_prep

Image.MAX_IMAGE_PIXELS = None

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Native test-image canvas dimensions
NATIVE_SIZE: Dict[str, int] = {"levir": 1024, "dsifn": 512, "whu": 512}


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #
def to_binary(mask: Any) -> np.ndarray:
    """Universal binarizer for change masks."""
    return (np.asarray(mask) > 0).astype(np.uint8)


def boundary_from_mask(y: np.ndarray, k: int = 3) -> np.ndarray:
    """Extract morphological gradient boundary targets (dilation - erosion)."""
    y = y.astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return ((cv2.dilate(y, ker) - cv2.erode(y, ker)) > 0).astype(np.float32)


def norm_img(pil_or_arr: Any) -> np.ndarray:
    """Normalize RGB image with ImageNet mean and std."""
    if isinstance(pil_or_arr, np.ndarray):
        a = pil_or_arr.astype(np.float32) / 255.0
    else:
        a = np.asarray(pil_or_arr.convert("RGB"), dtype=np.float32) / 255.0
    return (a - IMAGENET_MEAN) / IMAGENET_STD


def _crop_like_slice(im: Image.Image, r0: int, c0: int, c: int) -> Image.Image:
    """Crop image box [r0:r0+c, c0:c0+c] clamped to boundaries."""
    W, H = im.size
    return im.crop((c0, r0, min(c0 + c, W), min(r0 + c, H)))


def read_mask(mask_path: str) -> np.ndarray:
    """Read a change mask supporting .png, .jpg, and float .tif/.tiff."""
    if mask_path.lower().endswith((".tif", ".tiff")):
        try:
            import tifffile
            return to_binary(tifffile.imread(mask_path))
        except Exception:
            return to_binary(Image.open(mask_path))
    return to_binary(Image.open(mask_path))


# --------------------------------------------------------------------------- #
# Per-Dataset Discovery (Dynamic Globbing)
# --------------------------------------------------------------------------- #
def levir_triples(data_root: str, split: str) -> List[Tuple[str, str, str]]:
    """Discover LEVIR-CD (A, B, label) file triples."""
    A = sorted(glob.glob(os.path.join(data_root, "**", split, "A", "*.png"), recursive=True))
    out = []
    for a in A:
        b = a.replace(os.sep + "A" + os.sep, os.sep + "B" + os.sep)
        m = a.replace(os.sep + "A" + os.sep, os.sep + "label" + os.sep)
        out.append((a, b, m))
    if not out:
        raise FileNotFoundError(f"No LEVIR-CD '{split}' image pairs found under {data_root}.")
    return out


def dsifn_triples(data_root: str, split: str) -> List[Tuple[str, str, str]]:
    """Discover DSIFN-CD (t1, t2, mask) file triples."""
    t1 = sorted(glob.glob(os.path.join(data_root, "**", split, "t1", "*.jpg"), recursive=True))
    out = []
    for a in t1:
        i = os.path.splitext(os.path.basename(a))[0]
        b = a.replace(os.sep + "t1" + os.sep, os.sep + "t2" + os.sep)
        base_split = os.path.dirname(os.path.dirname(a))
        m = os.path.join(base_split, "mask", i + (".tif" if split == "test" else ".png"))
        out.append((a, b, m))
    if not out:
        raise FileNotFoundError(f"No DSIFN-CD '{split}' image pairs found under {data_root}.")
    return out


def whu_triples(
    data_root: str, cache_dir: str, split: str, qa: bool = True
) -> List[Tuple[str, str, str]]:
    """Discover or build WHU-CD change pairs using whu_prep."""
    return whu_prep.build_whu_index(data_root, cache_dir, split, qa=qa)


def get_triples(
    dataset: str,
    data_root: str,
    cache_dir: str,
    split: str,
    qa: bool = True,
) -> List[Tuple[str, str, str]]:
    """Unified entry point returning list of (t1_path, t2_path, mask_path)."""
    dataset = dataset.lower()
    if dataset == "levir":
        return levir_triples(data_root, split)
    if dataset == "dsifn":
        return dsifn_triples(data_root, split)
    if dataset == "whu":
        # WHU standard release has train and test; val uses trailing train tiles
        if split == "val":
            tr = whu_triples(data_root, cache_dir, "train", qa=qa)
            return tr[-64:]
        return whu_triples(data_root, cache_dir, split, qa=qa)
    raise ValueError(f"Unknown dataset '{dataset}'. Supported: levir, dsifn, whu.")


# --------------------------------------------------------------------------- #
# Virtual 256-Tile Training Dataset
# --------------------------------------------------------------------------- #
def build_tile_index(triples: List[Tuple[str, str, str]], native: int, tile: int = 256) -> List[dict]:
    """Index non-overlapping 256x256 crop windows across full images."""
    n = max(1, native // tile)
    rows = []
    for t1, t2, m in triples:
        for r in range(n):
            for c in range(n):
                rows.append({
                    "t1": t1,
                    "t2": t2,
                    "mask": m,
                    "row": r * tile,
                    "col": c * tile,
                    "size": tile,
                })
    return rows


class TileDataset(Dataset):
    """Bitemporal change detection dataset over virtual 256x256 crop tiles."""

    def __init__(
        self,
        tile_index: List[dict],
        train: bool = True,
        photometric: bool = True,
        crop_jitter: bool = False,
    ):
        self.items = tile_index
        self.train = train
        self.photometric = photometric
        self.crop_jitter = crop_jitter

    def __len__(self) -> int:
        return len(self.items)

    def _photo(self, a: np.ndarray) -> np.ndarray:
        """Appearance augmentation for the photometric invariance objective."""
        a = a.copy()
        a = a * np.random.uniform(0.7, 1.3)                                 # Brightness
        a = (a - a.mean()) * np.random.uniform(0.7, 1.3) + a.mean()         # Contrast
        g = np.random.uniform(0.7, 1.4)                                     # Gamma
        a = np.sign(a) * (np.abs(a) ** g)
        a = a + np.random.normal(0, 0.02, a.shape).astype(np.float32)       # Sensor noise
        return a.astype(np.float32)

    def _load_crop(self, rec: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        im1, im2 = Image.open(rec["t1"]), Image.open(rec["t2"])
        y = read_mask(rec["mask"])
        H, W = y.shape[:2]
        c = rec["size"]
        r0, c0 = rec["row"], rec["col"]

        if self.crop_jitter and self.train:
            r0 = np.random.randint(0, max(1, H - c + 1))
            c0 = np.random.randint(0, max(1, W - c + 1))

        r0 = min(r0, max(0, H - c))
        c0 = min(c0, max(0, W - c))

        t1 = norm_img(_crop_like_slice(im1, r0, c0, c))
        t2 = norm_img(_crop_like_slice(im2, r0, c0, c))
        y = y[r0 : r0 + c, c0 : c0 + c]

        # Reflect-pad if image slice is smaller than tile
        if t1.shape[0] < c or t1.shape[1] < c:
            ph, pw = c - t1.shape[0], c - t1.shape[1]
            t1 = np.pad(t1, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            t2 = np.pad(t2, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            y = np.pad(y, ((0, ph), (0, pw)), mode="constant")
        return t1, t2, y

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.items[idx]
        x1, x2, y = self._load_crop(rec)

        if self.train:
            # Random horizontal and vertical flips, 90-degree rotations
            if np.random.rand() < 0.5:
                x1, x2, y = x1[:, ::-1], x2[:, ::-1], y[:, ::-1]
            if np.random.rand() < 0.5:
                x1, x2, y = x1[::-1], x2[::-1], y[::-1]
            k = np.random.randint(4)
            x1, x2, y = np.rot90(x1, k), np.rot90(x2, k), np.rot90(y, k)

        x1 = np.ascontiguousarray(x1)
        x2 = np.ascontiguousarray(x2)
        y = np.ascontiguousarray(y)
        ybnd = boundary_from_mask(y)

        sample = {
            "x1": torch.from_numpy(x1).permute(2, 0, 1).float(),
            "x2": torch.from_numpy(x2).permute(2, 0, 1).float(),
            "y": torch.from_numpy(y[None].astype(np.float32)),
            "ybnd": torch.from_numpy(ybnd[None]),
        }

        if self.train and self.photometric:
            sample["x1a"] = torch.from_numpy(
                np.ascontiguousarray(self._photo(x1))
            ).permute(2, 0, 1).float()
            sample["x2a"] = torch.from_numpy(
                np.ascontiguousarray(self._photo(x2))
            ).permute(2, 0, 1).float()

        return sample


# --------------------------------------------------------------------------- #
# Evaluation Items (Native Full-Canvas Evaluation)
# --------------------------------------------------------------------------- #
class EvalItem:
    """Encapsulates a full-size native image pair and ground truth mask."""

    __slots__ = ("id", "t1", "t2", "mask")

    def __init__(self, image_id: str, t1: str, t2: str, mask: str):
        self.id = image_id
        self.t1 = t1
        self.t2 = t2
        self.mask = mask

    def load(self) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        x1 = torch.from_numpy(norm_img(Image.open(self.t1))).permute(2, 0, 1).float()
        x2 = torch.from_numpy(norm_img(Image.open(self.t2))).permute(2, 0, 1).float()
        gt = read_mask(self.mask)
        return x1, x2, gt


def eval_items(triples: List[Tuple[str, str, str]]) -> List[EvalItem]:
    out = []
    for t1, t2, m in triples:
        out.append(EvalItem(os.path.splitext(os.path.basename(t1))[0], t1, t2, m))
    return out


# --------------------------------------------------------------------------- #
# Dataset Statistics and Validation Assertions
# --------------------------------------------------------------------------- #
def compute_stats(dataset: str, data_root: str, cache_dir: str) -> dict:
    stats = {"dataset": dataset, "native": NATIVE_SIZE.get(dataset)}
    for split in ("train", "val", "test"):
        try:
            trips = get_triples(dataset, data_root, cache_dir, split, qa=False)
        except Exception as e:
            stats[split] = {"error": str(e)[:120]}
            continue
        tiles = build_tile_index(trips, NATIVE_SIZE.get(dataset, 512))
        ratios = []
        for t in np.random.RandomState(0).choice(
            len(trips), size=min(30, len(trips)), replace=False
        ):
            ratios.append(read_mask(trips[int(t)][2]).mean())
        stats[split] = {
            "images": len(trips),
            "tiles": len(tiles),
            "change_ratio": float(np.mean(ratios)) if ratios else 0.0,
        }
    return stats


def write_stats(datasets: List[str], data_root: str, cache_dir: str) -> str:
    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    allstats = {}
    for ds in datasets:
        try:
            allstats[ds] = compute_stats(ds, data_root, cache_dir)
        except Exception as e:
            allstats[ds] = {"error": str(e)[:160]}
    path = out / "stats.json"
    with open(path, "w") as f:
        json.dump(allstats, f, indent=2)
    return str(path)


def assert_loader_ok(dataset: str, data_root: str, cache_dir: str, n: int = 20) -> None:
    """Run data integrity sanity checks on sample crops."""
    trips = get_triples(dataset, data_root, cache_dir, "train", qa=False)
    idx = build_tile_index(trips, NATIVE_SIZE.get(dataset, 512))
    ds = TileDataset(idx, train=True)
    sel = np.random.RandomState(0).choice(len(ds), size=min(n, len(ds)), replace=False)
    for i in sel:
        s = ds[int(i)]
        y = s["y"].numpy()
        assert set(np.unique(y)).issubset({0.0, 1.0}), f"{dataset}: mask values not strictly binary"
        assert s["x1"].shape == s["x2"].shape, f"{dataset}: t1 and t2 dimension mismatch"
        assert s["x1"].shape[-2:] == (256, 256), f"{dataset}: crop dimensions are not 256x256"
    print(f"[Loader QA] {dataset}: {len(sel)} sample crops verified successfully.")
