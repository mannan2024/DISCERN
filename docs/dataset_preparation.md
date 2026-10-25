# Dataset Preparation & Verification

DISCERN evaluates on three established benchmark datasets: **LEVIR-CD**, **WHU-CD**, and **DSIFN-CD**.

---

## Directory Organization

Prepare datasets under a common data root directory (e.g., `./data` or an external drive specified via `--data-root` / `DISCERN_DATA_ROOT`):

```
data/
├── LEVIR-CD/
│   ├── train/
│   │   ├── A/             # Pre-change images (.png, 1024x1024)
│   │   ├── B/             # Post-change images (.png, 1024x1024)
│   │   └── label/         # Change masks (.png, 1024x1024)
│   ├── val/
│   │   ├── A/
│   │   ├── B/
│   │   └── label/
│   └── test/
│       ├── A/
│       ├── B/
│       └── label/
│
├── DSIFN/
│   ├── train/
│   │   ├── t1/            # Pre-change images (.jpg, 512x512)
│   │   ├── t2/            # Post-change images (.jpg, 512x512)
│   │   └── mask/          # Change masks (.png, 512x512)
│   ├── val/
│   └── test/
│       ├── t1/
│       ├── t2/
│       └── mask/          # Note: test masks are read as float .tif
│
└── WHU-CD/
    └── 1. The two-period image data/
        ├── 2012/
        │   └── splited_images/
        │       ├── train/image/  (*.tif)
        │       └── test/image/   (*.tif)
        ├── 2016/
        │   └── splited_images/
        │       ├── train/image/  (*.tif)
        │       └── test/image/   (*.tif)
        └── change_label/
            ├── train/change_label.tif  (Whole-area change raster)
            └── test/change_label.tif   (Whole-area change raster)
```

---

## Dataset Rules & Critical Caveats

### 1. Universal Binarization Rule
In many remote sensing repositories, code incorrectly binarizes change masks using `mask == 255` or `mask / 255`. In real-world benchmarks, ground truth labels frequently use values `{0, 1}` or non-255 encodings. DISCERN strictly enforces:
```python
def to_binary(mask):
    return (np.asarray(mask) > 0).astype(np.uint8)
```

### 2. The WHU-CD Ground Truth Trap
In the official WHU Building Change Detection dataset release:
- The 512x512 tile masks located in `splited_images/.../label/` are **single-epoch building footprints**, *not* change masks.
- The actual change ground truth is the comprehensive raster file `change_label.tif`.
- DISCERN includes an automated resolver (`datasets/whu_prep.py`) that slices `change_label.tif` to match the 512x512 image tiles and executes an automated QA gate verifying the change ratio (expected band: 0.5% - 15%, typically ~3.8% in WHU) and building footprint coverage.

### 3. DSIFN Test Mask Encodings
In the official DSIFN dataset, the test set masks are distributed as 32-bit floating-point TIFF files (`.tif`), whereas training masks are 8-bit PNGs. DISCERN's loader automatically handles float TIFF reading via `tifffile` and converts them to binary change masks.

---

## Automated Data Preparation & Verification

Run the verification script to prepare the WHU change cache, validate all dataset structures, and generate `stats.json`:

```bash
# Verify all datasets
python prepare_data.py --data-root ./data

# Verify only WHU with QA gate
python prepare_data.py --data-root ./data --datasets whu
```

Upon completion, `data_cache/stats.json` will record tile counts and measured change ratios across all splits.
