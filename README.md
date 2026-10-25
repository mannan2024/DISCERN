<div align="center">

# DISCERN
### Disentangled Siamese Cross-Scale Representation Network for Bi-Temporal Remote Sensing Change Detection

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-brightgreen.svg)]()

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#key-contributions">Key Contributions</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#supported-benchmarks">Supported Benchmarks</a> •
  <a href="#installation">Installation</a> •
  <a href="#dataset-preparation">Dataset Preparation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#repository-structure">Repository Structure</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

Bi-temporal remote sensing change detection (CD) aims to identify surface alterations from optical satellite and aerial imagery acquired over the same geographic scene at distinct epochs. In practical Earth observation scenarios, bi-temporal image pairs often exhibit substantial non-semantic variations—such as seasonal phenology, solar illumination disparities, sensor radiometric noise, and atmospheric effects—alongside sub-pixel spatial registration discrepancies. Standard deep networks tend to conflate these environmental nuisances with real semantic changes, generating spurious false alarms and degraded boundary contours.

**DISCERN** (*Disentangled Siamese Cross-Scale Representation Network*) introduces an end-to-end framework that explicitly disentangles semantic land-cover features from temporal nuisance variations across multi-scale hierarchical representations. Coupled with learned cross-temporal local alignment and boundary-regularized multi-scale decoding, DISCERN delivers robust, high-fidelity change maps on complex remote sensing benchmarks.

<p align="center">
  <img src="assets/figures/overall_workflow.svg" width="95%" alt="DISCERN Workflow Overview" />
</p>

---

## Key Contributions

1. **Temporal Feature Disentanglement (TFD)**: A multi-scale disentangler that decomposes hierarchical encoder features into semantic *content* codes (capturing invariant land-cover structures) and temporal *nuisance* codes (capturing ephemeral illumination and seasonal variations), enforced through an augmented-view invariance constraint and feature reconstruction.
2. **Cross-Temporal Local Alignment (CTLA)**: A lightweight spatial alignment module operating on high-level semantic representations that predicts continuous 2D displacement fields to compensate for residual sub-pixel co-registration errors.
3. **Multi-Scale Change Embedding & Dual-Head MLP Decoder**: A multi-scale fusion mechanism that integrates bi-temporal content features with explicit difference representations, followed by unified decoding into dual heads: a binary change detection head and a morphological boundary regularization head.
4. **Principled Multi-Task Optimization**: Simultaneous training across segmentation (Dice + Focal), boundary binary cross-entropy, photometric invariance, code reconstruction, statistical decorrelation, and flow smoothness.

<p align="center">
  <img src="assets/figures/DISCERN_core_novelty.svg" width="95%" alt="DISCERN Core Novelty" />
</p>

---

## Architecture

<p align="center">
  <img src="assets/figures/DISCERN_architecture.svg" width="95%" alt="DISCERN Detailed Architecture" />
</p>

### Pipeline Breakdown
- **Siamese Hierarchical Encoder**: Accepts pre-change ($T_1$) and post-change ($T_2$) images and extracts 4-stage feature maps ($1/4, 1/8, 1/16, 1/32$) using an efficient Mix Transformer backbone (`MiT-B1`).
- **Temporal Feature Disentangler (TFD)**: At each feature pyramid level, features $F$ are mapped into content codes $C$ and nuisance codes $N$. A reconstruction projection ensures full information preservation: $\hat{F} = \text{Conv}_{1\times1}([C, N])$.
- **Cross-Temporal Local Alignment (CTLA)**: At coarse scales, CTLA estimates sub-pixel offset vectors $\Delta p$ clamped to $\pm 3$ pixels to differentiably warp $C_2$ toward $C_1$ using bilinear grid sampling.
- **Change Embedding**: Combines bi-temporal content and their absolute magnitude difference: $E = \text{Conv}([C_1, C_{2a}, |C_1 - C_{2a}|])$.
- **SegFormer-Style MLP Decoder**: Embeddings across all four stages are projected to channel width $128$, upsampled to $1/4$ resolution, and decoded into:
  - **Change Head**: Predicts change probability map.
  - **Boundary Head**: Predicts high-frequency edge contours.

For in-depth mathematical formulations, see [docs/architecture.md](docs/architecture.md).

---

## Supported Benchmarks

The repository provides training configurations, dataset indexing, and evaluation routines for three primary remote sensing change detection benchmarks:

- **LEVIR-CD**: High-resolution building change detection dataset with $1024 \times 1024$ bitemporal optical image pairs.
- **WHU-CD**: High-resolution aerial building change detection dataset with whole-area ground truth rasters and automated spatial tile alignment.
- **DSIFN-CD**: High-resolution satellite change detection dataset covering multiple cities with extreme radiometric, seasonal, and phenological shifts.

Evaluation is performed strictly on native full-resolution test scenes using sliding-window inference with seamless padding and unified metrics calculation.

---

## Installation

### Prerequisites
- Python $\ge$ 3.9
- CUDA $\ge$ 11.8 (for GPU acceleration)
- PyTorch $\ge$ 2.0

### Setup Environment
```bash
# Clone the repository
git clone https://github.com/placeholder/DISCERN.git
cd DISCERN

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Quick Sanity Test
Run the self-contained verification demo (requires no datasets or downloads):
```bash
python demo/quick_demo.py
```
This tests model initialization, multi-scale forward pass, loss calculation, backward gradient pass, and sliding-window inference in under 5 seconds.

---

## Dataset Preparation

DISCERN supports **LEVIR-CD**, **WHU-CD**, and **DSIFN-CD**. Prepare your data directory as follows:

```
data/
├── LEVIR-CD/
│   ├── train/{A, B, label}
│   ├── val/{A, B, label}
│   └── test/{A, B, label}
├── DSIFN/
│   ├── train/{t1, t2, mask}
│   ├── val/{t1, t2, mask}
│   └── test/{t1, t2, mask}
└── WHU-CD/
    └── 1. The two-period image data/
        ├── 2012/splited_images/{train,test}/image
        ├── 2016/splited_images/{train,test}/image
        └── change_label/{train,test}/change_label.tif
```

Run the automated dataset verification and cache builder:
```bash
python prepare_data.py --data-root ./data
```
See [docs/dataset_preparation.md](docs/dataset_preparation.md) for detailed dataset rules and WHU change-raster alignment handling.

---

## Quick Start

### 1. Training
Train DISCERN on LEVIR-CD:
```bash
python train.py --dataset levir --data-root ./data --batch 8 --epochs 100
```

Train on all three datasets:
```bash
python train.py --datasets levir dsifn whu --data-root ./data --batch 8
```

Execute a 2-epoch smoke test on real data:
```bash
python train.py --dataset levir --data-root ./data --smoke
```

### 2. Evaluation
Evaluate an existing checkpoint on test imagery:
```bash
python eval.py --checkpoint /path/to/checkpoint.pt \
               --dataset levir \
               --data-root ./data \
               --out-dir ./eval_output
```

### 3. Inference on Custom Image Pairs
Detect changes on arbitrary bi-temporal satellite images:
```bash
python predict.py --checkpoint /path/to/checkpoint.pt \
                  --t1 path/to/t1.png \
                  --t2 path/to/t2.png \
                  --out-dir ./predictions
```

Outputs include:
- `*_prob.png`: Floating-point probability map scaled to `[0, 255]`
- `*_mask.png`: Binary change mask (`0` = no change, `255` = change)
- `*_overlay.png`: Visual change overlay on the post-change image.

---

## Repository Structure

```
DISCERN/
├── configs/                          # Reproducible YAML configurations
│   ├── _base_.yaml                   # Canonical base parameters
│   ├── discern_levir.yaml            # LEVIR-CD configuration
│   ├── discern_whu.yaml              # WHU-CD configuration
│   └── discern_dsifn.yaml            # DSIFN-CD configuration
├── datasets/                         # Dataset loaders and preparation
│   ├── cd_dataset.py                 # Virtual 256-tile dataset & evaluation items
│   ├── whu_prep.py                   # WHU change raster resolver & QA gate
│   └── prepare_data.py               # Dataset indexing & stats generator
├── models/                           # Core neural architecture
│   ├── discern.py                    # DISCERN, TFD, CTLA, ChangeEmbed, MLPDecoder
│   └── losses.py                     # Dice, Focal, Boundary, Invariance, Reconstruction
├── utils/                            # Utilities and runtime engine
│   ├── checkpoint.py                 # Atomic saving, loading, RNG state management
│   ├── config.py                     # Configuration resolution & hashing
│   ├── engine.py                     # Training loop, AMP, LR schedule, evaluation
│   ├── infer.py                      # Sliding-window inference with seamless padding
│   ├── metrics.py                    # Global and per-image evaluation accumulators
│   ├── registry.py                   # Manifest and experiment stage ledger
│   └── viz.py                        # Springer-Nature (NPG) publication plotting
├── demo/                             # Quick-start sanity demo
│   └── quick_demo.py                 # End-to-end forward/backward pipeline test
├── docs/                             # Comprehensive technical documentation
│   ├── architecture.md               # Detailed equations and tensor flows
│   ├── dataset_preparation.md        # Data download and directory layouts
│   └── training_and_evaluation.md    # Experiment reproduction and flags
├── assets/                           # Vector diagrams of model design and workflow
│   └── figures/
│       ├── DISCERN_architecture.svg
│       ├── DISCERN_core_novelty.svg
│       ├── overall_workflow.svg
│       └── TFD.svg
├── train.py                          # Main model training script
├── eval.py                           # Standalone evaluation script
├── predict.py                        # Custom bitemporal inference script
├── prepare_data.py                   # Root dataset preparation wrapper
├── requirements.txt                  # Python dependency specifications
├── pyproject.toml                    # Package metadata
├── .gitignore                        # Standard remote-sensing & ML ignores
├── LICENSE                           # Apache-2.0 License
└── CITATION.cff                      # Citation metadata
```

---

## Citation

If you find DISCERN useful in your research or applications, please cite:

```bibtex
@article{discern2026,
  title={DISCERN: Disentangled Siamese Cross-Scale Representation Network for Bi-Temporal Remote Sensing Change Detection},
  author={Karim, Mannan and Contributors},
  journal={arXiv preprint},
  year={2026}
}
```

---

## License

This project is licensed under the Apache 2.0 License. See the [LICENSE](LICENSE) file for details.
