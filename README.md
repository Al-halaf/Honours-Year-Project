# Catheter and Guidewire Segmentation in Endovascular Intervention

> **COMP390 Honours Year Project — University of Liverpool, 2025/26**
> 
> 🏆 **Achieved a grade of 70% (First Class)**

---

## Overview

This project addresses the automated segmentation of catheters and guidewires in fluoroscopic X-ray images — a clinically significant problem in medical image analysis with applications in robotic-assisted navigation, collision detection, and post-procedure analysis.

The task is characterised by:
- Extreme foreground-to-background class imbalance (~267:1)
- Structures as thin as 1–3 pixels at 256×256 resolution
- High intra-class appearance variability across patients and imaging conditions

Three deep learning segmentation architectures are systematically evaluated — **UNet**, **TransUNet**, and **KM-UNet** — under identical training conditions. The project's primary contribution is a **Modified KM-UNet** incorporating five targeted improvements for thin elongated structure segmentation.

---

## Results

| Model | Dice Score | Jaccard Index | Mean IoU | Pixel Accuracy |
|---|---|---|---|---|
| U-Net | 51.87 | 53.92 | 31.10 | 63.50 |
| TransU-Net | 53.90 | 58.01 | 37.26 | 68.44 |
| KM-UNet | 55.69 | 59.14 | 38.95 | 75.54 |
| **Modified KM-UNet** | **58.16** | **60.66** | **41.23** | 74.47 |

**Per-class results (Modified KM-UNet):**

| Class | Dice Score | IoU |
|---|---|---|
| Catheter | 63.85 | 46.89 |
| Guidewire | 52.47 | 35.57 |

---

## Architecture: Modified KM-UNet

The Modified KM-UNet builds on the original KM-UNet with five targeted modifications:

1. **Directional Convolutional Layers** — Multi-branch convolutions with horizontal (1×7), vertical (7×1), dilated, and diagonal kernels to capture strongly directional catheter/guidewire structures.

2. **Anti-Aliased Downsampling (BlurPool)** — Replaces standard max-pooling with a low-pass Gaussian filter before stride-2 subsampling, making downsampling approximately shift-invariant and preventing thin structures from vanishing between encoder stages.

3. **Dilated Bottleneck** — Parallel atrous convolutions with dilation rates of 1, 3, 5, and 7 at the bottleneck, providing multi-scale contextual representation for structures spanning large portions of the image.

4. **Attention-Gated Skip Connections** — Soft spatial attention masks applied to encoder skip features, suppressing background-dominated activations before they reach the decoder.

5. **Topology Guidance Module (TGM) & Gated Topology Cross-Attention (GTCA)** — Auxiliary skeleton and distance transform prediction heads that provide topology priors to each decoder stage, encouraging connectivity preservation in thin structures.

---

## Repository Structure

```
├── Dataset.py          # Dataset loading, augmentation, and topology GT pre-computation
├── KMUnet.py           # Modified KM-UNet and baseline KM-UNet implementations
├── Unet.py             # Standard U-Net baseline
├── Transunet.py        # TransUNet baseline (Tiny ViT backbone)
├── kan.py              # KAN (Kolmogorov-Arnold Network) layer implementation
├── Loss.py             # FocalDice composite loss with topology auxiliary losses
├── Train.py            # Training loop with early stopping and NaN detection
├── Test.py             # Evaluation metrics and prediction visualisation
├── Speed.py            # Inference speed benchmarking
└── Dissertation.pdf    # Full dissertation
```

---

## Dataset

The project uses the **CathAction** dataset — a publicly available benchmark for catheter and guidewire segmentation in fluoroscopic X-ray images, comprising 18,758 training images and 4,691 test images with pixel-level annotations.

> 📂 **Dataset link:** `[ADD DATASET LINK HERE]`

The dataset should be organised as follows:

```
Dataset/
└── segmentation/
    ├── animal_train/
    │   ├── images/
    │   ├── masks/
    │   └── topo_gt/        # Auto-generated on first run
    ├── phantom_train/
    │   ├── images/
    │   ├── masks/
    │   └── topo_gt/
    ├── animal_test/
    │   ├── images/
    │   └── masks/
    └── phantom_test/
        ├── images/
        └── masks/
```

---

## Original KM-UNet

This project builds upon the KM-UNet architecture by Zhang et al. (2025).

> 🔗 **Original KM-UNet repository:** `[ADD KMUNET GITHUB LINK HERE]`

---

## Setup & Usage

### Requirements

```bash
pip install torch torchvision timm scikit-image scipy tqdm matplotlib numpy
```

### Training

```bash
python Train.py
```

Training configuration can be adjusted at the bottom of `Train.py`. By default it trains the Modified KM-UNet for up to 100 epochs with early stopping (patience 30), saving the best checkpoint to `kmunnet.pth`.

### Evaluation

```bash
python Test.py
```

Loads the saved checkpoint, computes Dice, Jaccard Index, mIoU, and pixel accuracy on the test set, and saves visualisations and a results summary to disk.

### Inference Speed Benchmark

```bash
python Speed.py
```

---

## Training Details

| Hyperparameter | Value |
|---|---|
| Optimiser | AdamW |
| Learning rate | 1×10⁻³ |
| Weight decay | 5×10⁻⁵ |
| LR schedule | Cosine Annealing with Warm Restarts (T₀=20) |
| Batch size | 16 |
| Max epochs | 100 |
| Early stopping patience | 30 epochs |
| Gradient clipping | 1.0 |
| Input resolution | 256×256 |

---

## Loss Function

A composite **FocalDice** loss is used to address the severe class imbalance:

- **Focal Loss** with per-class weights derived from inverse pixel frequency, focusing training on rare foreground pixels.
- **Dice Loss** computed over foreground classes only, directly optimising the overlap metric.
- **Auxiliary topology losses** for TGM supervision: weighted binary cross-entropy for skeleton maps and SmoothL1 for distance transform regression.

---

## Inference Speed

| Model | Latency (ms/image) | FPS | Parameters |
|---|---|---|---|
| U-Net | 2.8 | 357.6 | 3.3M |
| TransUNet | 11.5 | 86.8 | 24.3M |
| KM-UNet | 17.0 | 58.8 | 5.7M |
| Modified KM-UNet | 19.0 | 52.6 | 6.4M |

All models operate above the 15–30 FPS threshold required for real-time fluoroscopic guidance.

---

## References

- Ronneberger, O., Fischer, P. and Brox, T. (2015) — U-Net
- Chen, J. et al. (2021) — TransUNet
- Zhang, Y. et al. (2025) — KM-UNet
- Zhang, R. (2019) — BlurPool (shift-invariant downsampling)
- Oktay, O. et al. (2018) — Attention U-Net
- Lin, T.-Y. et al. (2017) — Focal Loss
- Huang, B. et al. (2024) — CathAction dataset

---

## Author

**Mohamed Al-halaf** — BSc Computer Science, University of Liverpool  
COMP390 Honours Year Project, 2025/26
