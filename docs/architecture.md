# DISCERN Architecture & Methodology

## Overview

**DISCERN** (*Disentangled Siamese Cross-Scale Representation Network*) is a deep neural framework engineered for high-resolution bi-temporal remote sensing change detection (CD). Remote sensing imagery acquired across different epochs suffers from significant non-semantic discrepancies—including seasonal phenological variations, solar illumination angles, sensor noise, and atmospheric conditions—alongside subtle pixel co-registration misalignments. 

DISCERN explicitly decouples semantic land-cover characteristics from temporal nuisance variations via multi-scale latent disentanglement and local sub-pixel registration.

---

## Architectural Workflow

```
   Pre-Change Image (T1)           Post-Change Image (T2)
           │                                 │
           ▼                                 ▼
┌────────────────────────────────────────────────────────┐
│     Hierarchical Siamese Encoder (MiT-B1 / ResNet34)   │
│         4 Multi-Scale Feature Stages: /4, /8, /16, /32  │
└────────────────────────────────────────────────────────┘
           │                                 │
          F1                                F2
           │                                 │
           ▼                                 ▼
┌────────────────────────────────────────────────────────┐
│        Temporal Feature Disentangler (TFD)             │
│   F1 -> C1 (Content), N1 (Nuisance), R1 (Recon)        │
│   F2 -> C2 (Content), N2 (Nuisance), R2 (Recon)        │
└────────────────────────────────────────────────────────┘
           │                                 │
           │ C1                              │ C2
           │                                 ▼
           │                     ┌───────────────────────┐
           │                     │ Cross-Temporal Local  │
           │                     │ Alignment (CTLA)      │
           │                     └───────────────────────┘
           │                                 │
           │                                C2a (Warped)
           ▼                                 ▼
┌────────────────────────────────────────────────────────┐
│         Multi-Scale Change Embedding Module            │
│          Embed_i = Conv([C1, C2a, |C1 - C2a|])         │
└────────────────────────────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│        Multi-Scale SegFormer MLP Decoder               │
│   All scales projected to dim=128, upsampled & fused   │
└────────────────────────────────────────────────────────┘
              │                             │
              ▼                             ▼
   ┌───────────────────────┐    ┌───────────────────────┐
   │      Change Head      │    │     Boundary Head     │
   │  Binary Segmentation  │    │  Contour Regularizer  │
   └───────────────────────┘    └───────────────────────┘
```

---

## Core Components

### 1. Hierarchical Siamese Backbone
Bi-temporal optical inputs $X_1, X_2 \in \mathbb{R}^{3 \times H \times W}$ are processed by shared encoder weights to extract 4-scale pyramid feature maps $\{F_1^{(i)}, F_2^{(i)}\}_{i=1}^4$ at resolutions $\{H/4, H/8, H/16, H/32\}$. The primary backbone utilizes Mix Transformer (MiT-B1), offering efficient global receptive fields through spatial-reduction self-attention.

### 2. Temporal Feature Disentangler (TFD)
At each scale $i$, the representation $F \in \mathbb{R}^{C \times H_i \times W_i}$ is partitioned into semantic **Content** $C \in \mathbb{R}^{C_c \times H_i \times W_i}$ and temporal **Nuisance** $N \in \mathbb{R}^{C_n \times H_i \times W_i}$:
- $C_c = \max(16, \text{round}(C \times \text{content\_ratio}))$, where default $\text{content\_ratio} = 0.75$.
- $C_n = \max(8, C - C_c)$.
- Content projection: $C = \text{Conv}_{3\times3}(\text{BN}(\text{ReLU}(\text{Conv}_{3\times3}(F))))$.
- Nuisance projection: $N = \text{Conv}_{3\times3}(\text{BN}(\text{ReLU}(\text{Conv}_{3\times3}(F))))$.
- Information preservation: $R = \text{Conv}_{1\times1}([C, N])$, trained via $L_1$ reconstruction loss to ensure that $C$ and $N$ collectively retain all original spectral-spatial information.

### 3. Cross-Temporal Local Alignment (CTLA)
To compensate for residual geographic co-registration errors (typically 1 to 3 pixels), CTLA predicts a dense 2D sub-pixel offset field $\Delta p \in \mathbb{R}^{2 \times H_i \times W_i}$ at high semantic scales (stages 2 and 3):
$$\Delta p = \delta_{\max} \cdot \tanh(\text{Head}([C_1, C_2]))$$
where $\delta_{\max} = 3.0$ pixels. Feature $C_2$ is warped to $C_{2a}$ using differentiable bilinear grid sampling.

### 4. Multi-Scale Change Embedding
Rather than simple feature difference, DISCERN enriches the change representation by concatenating bi-temporal content with absolute difference:
$$E_i = \text{Conv}_{3\times3}([C_1^{(i)}, C_{2a}^{(i)}, |C_1^{(i)} - C_{2a}^{(i)}]|)$$

### 5. Multi-Scale MLP Decoder with Dual Heads
Embeddings $\{E_i\}_{i=1}^4$ are linearly projected to channel dimension $D=128$, bilinearly upsampled to $H/4 \times W/4$, concatenated, and fused:
- **Change Head**: $1\times 1$ conv producing change logit map $\hat{Y} \in \mathbb{R}^{1 \times H \times W}$.
- **Boundary Head**: $1\times 1$ conv producing boundary logit map $\hat{Y}_{bnd} \in \mathbb{R}^{1 \times H \times W}$.

---

## Training Objectives

The total loss is formulated as a multi-task composite objective:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{seg}} + \lambda_{\text{bnd}} \mathcal{L}_{\text{bnd}} + \lambda_{\text{inv}} \mathcal{L}_{\text{inv}} + \lambda_{\text{rec}} \mathcal{L}_{\text{rec}} + \lambda_{\text{dec}} \mathcal{L}_{\text{dec}} + \lambda_{\text{flow}} \mathcal{L}_{\text{flow}}$$

| Component | Formulation | Default Weight | Objective |
| :--- | :--- | :--- | :--- |
| $\mathcal{L}_{\text{seg}}$ | $\mathcal{L}_{\text{Dice}} + \mathcal{L}_{\text{Focal}}$ | $1.0$ | Primary change classification under class imbalance |
| $\mathcal{L}_{\text{bnd}}$ | Frequency-weighted BCE | $0.5$ | Sharp edge recovery and structural contour alignment |
| $\mathcal{L}_{\text{inv}}$ | $\text{MSE}(C, C^a)$ | $0.5$ ($1.0$ on DSIFN) | Invariance to photometric & radiometric jitter |
| $\mathcal{L}_{\text{rec}}$ | $\|R - F\|_1$ | $0.1$ | Information preservation across disentangled codes |
| $\mathcal{L}_{\text{dec}}$ | Frobenius norm of correlation | $0.01$ | Orthogonality between content and nuisance channels |
| $\mathcal{L}_{\text{flow}}$ | $\|\Delta p\|_2^2$ | $0.1$ | Smoothness and minimal magnitude on alignment flows |
