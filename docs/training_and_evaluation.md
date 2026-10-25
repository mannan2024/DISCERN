# Training and Evaluation Guide

## Quick Sanity Test

Before training on large datasets, verify that your environment, CUDA installation, and model forward/backward passes work properly:

```bash
python demo/quick_demo.py
```

---

## Model Training

### 1. Training on LEVIR-CD
Train DISCERN on LEVIR-CD for 100 epochs using AdamW with cosine annealing and Automatic Mixed Precision (AMP):

```bash
python train.py --dataset levir --data-root ./data --batch 8 --epochs 100
```

### 2. Training on WHU-CD
```bash
python train.py --dataset whu --data-root ./data --batch 8 --epochs 100
```

### 3. Training on DSIFN-CD
DSIFN-CD features severe radiometric and seasonal shifts. The configuration automatically scales the photometric invariance loss weight to `inv=1.0`:
```bash
python train.py --dataset dsifn --data-root ./data --batch 8 --epochs 100
```

### 4. Fast Smoke Run
To test the full training and evaluation loop on real data for 2 epochs:
```bash
python train.py --dataset levir --data-root ./data --smoke
```

---

## Training Outputs

Each training run produces structured artifacts under `<out-root>/<dataset>_seed<seed>/`:

```
experiments/levir_seed42/
├── config.yaml                       # Frozen configuration and SHA1 hash
├── checkpoints/
│   ├── best.pt                       # Checkpoint with highest validation F1
│   ├── last.pt                       # Atomic last-epoch checkpoint for resumption
│   └── epoch_50.pt                   # Mid-training checkpoint (iso-budget reference)
├── logs/
│   ├── metrics.csv                   # Per-epoch loss, val F1, learning rate, elapsed time
│   ├── train.log                     # Text log
│   └── tb/                           # TensorBoard event files
├── predictions/
│   ├── prob/*.png                    # Full-resolution uint8 probability maps (sigmoid * 255)
│   ├── mask/*.png                    # Binary change prediction masks
│   └── error_map/*.png               # RGB error maps (TP: white, TN: black, FP: red, FN: blue)
├── eval/
│   ├── test_metrics.json             # Global metrics (F1, IoU, P, R, OA, Kappa)
│   └── per_image_scores.csv          # Per-image breakdown
└── figures/
    ├── levir_seed42_training_dynamics.{png,svg,pdf}
    ├── levir_seed42_confusion.{png,svg,pdf}
    └── levir_seed42_metrics.{png,svg,pdf}
```

---

## Standalone Evaluation

Evaluate any saved checkpoint against a test dataset:

```bash
python eval.py --checkpoint experiments/levir_seed42/checkpoints/best.pt \
               --dataset levir \
               --data-root ./data \
               --out-dir ./eval_results
```

---

## Custom Inference (Predict)

Run change detection on user-supplied imagery:

### Single Pair
```bash
python predict.py --checkpoint experiments/levir_seed42/checkpoints/best.pt \
                  --t1 path/to/t1.png \
                  --t2 path/to/t2.png \
                  --out-dir ./predictions
```

### Batch Directory
```bash
python predict.py --checkpoint experiments/levir_seed42/checkpoints/best.pt \
                  --t1-dir path/to/t1_folder \
                  --t2-dir path/to/t2_folder \
                  --out-dir ./predictions
```
Output files include probability maps (`*_prob.png`), binary masks (`*_mask.png`), and color overlays (`*_overlay.png`).
