"""WHU-CD change-tile resolver, cache manager, and alignment QA gate.

Background:
    In the WHU Building Change Detection dataset, the 512x512 tile masks located under
    splited_images/.../label are individual single-epoch building FOOTPRINTS, not change ground truth.
    The real bi-temporal change GT is provided as a whole-area raster at
    change_label/{train,test}/change_label.tif.

    This module slices the ground truth change raster into 512x512 tiles aligned with the image tiles,
    caches them to `data_cache/whu/{split}/change/<tile>.png`, and executes a QA gate checking:
      1. Change ratio validity (~3.7% - 4.6% expected band)
      2. Visual alignment overlays
      3. Overlap with building footprint unions.
"""
from __future__ import annotations

import glob
import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

CHANGE_RATIO_BAND = (0.005, 0.15)
FOOTPRINT_COVERAGE_MIN = 0.55


def to_binary(mask) -> np.ndarray:
    return (np.asarray(mask) > 0).astype(np.uint8)


def find_whu_base(data_root: str) -> Optional[str]:
    root = Path(data_root)
    hits = list(root.glob("**/1. The two-period image data"))
    if hits:
        return str(hits[0])
    for d in root.glob("**/change_label"):
        parent = d.parent
        if (parent / "2012").exists():
            return str(parent)
    return None


def _read_tfw(tfw_path: str):
    try:
        with open(tfw_path) as f:
            vals = [float(x.strip()) for x in f.readlines()[:6]]
        return tuple(vals)  # A, D, B, E, C, F
    except Exception:
        return None


def _tile_world_bounds(tfw, w=512, h=512):
    A, D, B, E, C, F = tfw
    corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    xs, ys = [], []
    for col, row in corners:
        xs.append(C + col * A + row * B)
        ys.append(F + col * D + row * E)
    return min(xs) - abs(A) / 2, min(ys) - abs(E) / 2, max(xs) + abs(A) / 2, max(ys) + abs(E) / 2


def _resize_bin(y: np.ndarray) -> np.ndarray:
    if y.shape != (512, 512):
        y = np.asarray(Image.fromarray((y * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST)) > 0
        y = y.astype(np.uint8)
    return y


def _mode_a_tile(change_ds, tfw) -> Optional[np.ndarray]:
    from rasterio.windows import from_bounds
    left, bottom, right, top = _tile_world_bounds(tfw)
    try:
        win = from_bounds(left, bottom, right, top, change_ds.transform)
        arr = change_ds.read(1, window=win, boundless=True, fill_value=0)
    except Exception:
        return None
    return _resize_bin(to_binary(arr))


def _parse_index(name: str) -> Optional[int]:
    try:
        return int(name.split("_")[-1])
    except Exception:
        return None


def _mode_c_tile(change_ds, name: str, cols: int) -> Optional[np.ndarray]:
    from rasterio.windows import Window
    n = _parse_index(name)
    if n is None:
        return None
    row, col = n // cols, n % cols
    win = Window(col * 512, row * 512, 512, 512)
    arr = change_ds.read(1, window=win, boundless=True, fill_value=0)
    return _resize_bin(to_binary(arr))


def build_whu_index(
    data_root: str, cache_dir: str, split: str, qa: bool = True
) -> List[Tuple[str, str, str]]:
    """Build or load aligned WHU change dataset triples (t1, t2, mask)."""
    base = find_whu_base(data_root)
    if base is None:
        raise FileNotFoundError(
            f"WHU dataset structure not found under {data_root}. "
            f"Expected '1. The two-period image data' or a directory with '2012' and 'change_label'."
        )
    base = Path(base)
    img12 = base / "2012" / "splited_images" / split / "image"
    img16 = base / "2016" / "splited_images" / split / "image"
    change_raster = base / "change_label" / split / "change_label.tif"

    cache = Path(cache_dir) / "whu" / split / "change"
    cache.mkdir(parents=True, exist_ok=True)
    qa_dir = Path(cache_dir) / "whu" / "_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    tiles = sorted(glob.glob(str(img12 / "*.tif")))

    change_ds = None
    try:
        import rasterio
        if change_raster.exists():
            change_ds = rasterio.open(str(change_raster))
    except Exception:
        change_ds = None

    triples: List[Tuple[str, str, str]] = []
    if tiles and change_ds is not None:
        sample_tfw = os.path.splitext(tiles[0])[0] + ".tfw"
        mode = "A" if os.path.exists(sample_tfw) else "C"
        cols = math.ceil(change_ds.width / 512)
        for t12 in tiles:
            name = os.path.splitext(os.path.basename(t12))[0]
            t16 = img16 / f"{name}.tif"
            if not t16.exists():
                continue
            out = cache / f"{name}.png"
            if not out.exists():
                if mode == "A":
                    tfw = _read_tfw(os.path.splitext(t12)[0] + ".tfw")
                    y = _mode_a_tile(change_ds, tfw) if tfw else None
                else:
                    y = _mode_c_tile(change_ds, name, cols)
                if y is None:
                    y = np.zeros((512, 512), np.uint8)
                Image.fromarray((y * 255).astype(np.uint8)).save(out)
            triples.append((t12, str(t16), str(out)))
        change_ds.close()
    else:
        mode = "B"
        triples = _build_mode_b(base, cache, split)

    if qa:
        _qa_gate(triples, qa_dir, split, mode, base)
    return triples


def _build_mode_b(base: Path, cache: Path, split: str) -> List[Tuple[str, str, str]]:
    import rasterio
    from rasterio.windows import Window

    change_raster = base / "change_label" / split / "change_label.tif"
    triples: List[Tuple[str, str, str]] = []
    with rasterio.open(str(change_raster)) as ds:
        H, W = ds.height, ds.width
        gw = max(1, W // 512)
        for r in range(max(1, H // 512)):
            for c in range(gw):
                name = f"grid_{r}_{c}"
                out = cache / f"{name}.png"
                if not out.exists():
                    win = Window(c * 512, r * 512, 512, 512)
                    y = to_binary(ds.read(1, window=win))
                    Image.fromarray((y * 255).astype(np.uint8)).save(out)
                triples.append((
                    _mosaic_window(base, "2012", r, c, cache),
                    _mosaic_window(base, "2016", r, c, cache),
                    str(out),
                ))
    return triples


def _mosaic_window(base: Path, year: str, r: int, c: int, cache: Path) -> str:
    import rasterio
    from rasterio.windows import Window
    out_dir = cache.parent / "image" / year
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"grid_{r}_{c}.png"
    if out.exists():
        return str(out)
    whole = list((base / year / "whole_image").glob("*.tif"))
    if not whole:
        Image.fromarray(np.zeros((512, 512, 3), np.uint8)).save(out)
        return str(out)
    with rasterio.open(str(whole[0])) as ds:
        win = Window(c * 512, r * 512, 512, 512)
        arr = ds.read([1, 2, 3], window=win, boundless=True, fill_value=0)
    Image.fromarray(np.transpose(arr, (1, 2, 0)).astype(np.uint8)).save(out)
    return str(out)


def _footprint_union(base: Path, split: str, name: str) -> Optional[np.ndarray]:
    parts = []
    for year in ("2012", "2016"):
        p = base / year / "splited_images" / split / "label" / f"{name}.tif"
        if p.exists():
            parts.append(to_binary(Image.open(p)))
    if not parts:
        return None
    u = parts[0]
    for q in parts[1:]:
        u = (u | q).astype(np.uint8)
    return u


def _qa_gate(triples, qa_dir: Path, split: str, mode: str, base: Path) -> None:
    if not triples:
        raise RuntimeError(f"WHU {split}: no tiles built — alignment failed.")
    rng = np.random.RandomState(42)
    # Generate visual QA overlays
    for k, i in enumerate(rng.choice(len(triples), size=min(8, len(triples)), replace=False)):
        t1p, t2p, cp = triples[i]
        t1 = np.asarray(Image.open(t1p).convert("RGB"), np.float32)
        t2 = np.asarray(Image.open(t2p).convert("RGB"), np.float32)
        ch = to_binary(Image.open(cp))
        diff = np.abs(t1 - t2).mean(2)
        diff = (diff / (diff.max() + 1e-6) * 255).astype(np.uint8)
        overlay = np.stack([diff, diff, diff], -1).astype(np.float32)
        overlay[ch > 0] = 0.5 * overlay[ch > 0] + 0.5 * np.array([230, 75, 53])
        Image.fromarray(overlay.astype(np.uint8)).save(qa_dir / f"overlay_{split}_{k}.png")

    # Change ratio sanity gate
    ratios = [to_binary(Image.open(triples[i][2])).mean()
              for i in rng.choice(len(triples), size=min(200, len(triples)), replace=False)]
    ratio = float(np.mean(ratios)) if ratios else 0.0
    lo, hi = CHANGE_RATIO_BAND
    if not (lo <= ratio <= hi):
        raise AssertionError(
            f"WHU {split} change ratio {ratio:.4f} outside band {CHANGE_RATIO_BAND} "
            f"(mode {mode}). Inspect {qa_dir} for alignment validation."
        )

    # Footprint-coverage alignment check
    cov = []
    if mode in ("A", "C"):
        for i in rng.choice(len(triples), size=min(40, len(triples)), replace=False):
            t12 = triples[i][0]
            name = os.path.splitext(os.path.basename(t12))[0]
            fu = _footprint_union(base, split, name)
            ch = to_binary(Image.open(triples[i][2]))
            if fu is None or ch.sum() < 20 or fu.sum() < 50:
                continue
            cov.append((ch & fu).sum() / (ch.sum() + 1e-6))
        if cov and float(np.mean(cov)) < FOOTPRINT_COVERAGE_MIN:
            raise AssertionError(
                f"WHU {split} change-in-footprint coverage {np.mean(cov):.2f} < "
                f"{FOOTPRINT_COVERAGE_MIN} (mode {mode}) — check tile mapping in {qa_dir}."
            )
    cov_str = f" footprint_cov={np.mean(cov):.2f}" if cov else ""
    print(f"[WHU QA] split={split} mode={mode} change_ratio={ratio:.4f}{cov_str} OK ({len(triples)} tiles)")
