# Research Novelty: Illumination-Gated Skip Modulation (IG-Skip)
**Group No. 01 — Kanav Puri (2023MCB1298) & Shaurya Anant (2023CSB1313)**
**Dataset:** NightCity (Kanav Puri)

---

## 1. Technical Motivation & Problem Formulation

In the baseline 300-epoch evaluation on NightCity, we observed an extreme performance disparity:
- **Frequent classes** (road: 84.6%, sky: 82.8%, building: 74.4%) dominate the overall pixel accuracy (82.15%).
- **Tail/small classes collapsed completely to 0.0% IoU** (traffic light, rider, motorcycle, bicycle, train) or near-zero (terrain: 1.9%, bus: 2.8%, truck: 4.8%).
- Detailed confusion matrix inspection revealed that **77.2% of traffic light pixels and 65.7% of bus pixels were mistakenly predicted as `building`**.

### The Root Cause:
In the baseline Mamba U-Net (`NightCity/model.py`), skip connections are implemented as simple unweighted addition:
$$\text{Decoder Input} = \text{Decoder Feature} + \text{Encoder Skip Feature}$$

In nighttime urban imagery, high-intensity artificial light sources (headlights, streetlamps, neon signs) create intense **glare halos**, while unlit regions form deep shadow voids. In early encoder stages ($t_1, t_2$), features carry saturated glare activations and uninformative shadow noise. Blindly adding these features back into the decoder causes glare halos to bleed into adjacent structures, swallowing small traffic participants and signals into the background `building` class.

---

## 2. Proposed Method: Illumination-Gated Skip Modulation (IG-Skip)

Instead of unweighted addition, **IG-Skip** adaptively gates encoder skip features using a normalized scene luminance map:

```
Input RGB (B, 3, H, W)
   │
   ▼
[Luminance Prior: Y = 0.299R + 0.587G + 0.114B]  ──> (B, 1, H, W)
   │
   ▼  (Bilinear downsampled to stage resolution H_k, W_k)
[3x3 Spatial Halo Filter]
   │
   ▼
[1x1 Pointwise Channel Projection]
   │
   ▼
[Sigmoid Activation × 2.0]  ──> Gate G_k ∈ (0, 2), centered at 1.0
   │
   ▼
Modulated Skip:  t_k * G_k  ──> Added into Decoder Stage
```

### Mathematical Formulation:
1. **Photometric Luminance Extraction:**
   $$L(X) = 0.299\,R + 0.587\,G + 0.114\,B \in [0, 1]$$
2. **Multi-Scale Spatial-Channel Confidence Gate:**
   For each skip stage $k \in \{1, 2, 3, 4, 5\}$ with feature map $t_k \in \mathbb{R}^{B \times C_k \times H_k \times W_k}$:
   $$L_k = \text{Interpolate}(L(X), \text{size}=(H_k, W_k))$$
   $$G_k = 2.0 \cdot \sigma\left(\text{Conv}_{1 \times 1}\left(\text{Conv}_{3 \times 3}(L_k)\right)\right) \in (0, 2)^{B \times C_k \times H_k \times W_k}$$
3. **Modulated Skip Combination:**
   $$\text{Decoder Input}_k = \text{Decoder Feature}_k + \left(t_k \odot G_k\right)$$

### Identity Initialization Guarantee:
At initialization:
- The $3 \times 3$ spatial filter weights are set to an identity kernel.
- The $1 \times 1$ channel projection weights and biases are set to zero.
- Because $2.0 \cdot \sigma(0) = 1.0$, the gate initially produces $G_k = 1.0$ everywhere.
- **Result:** Training starts exactly from the proven baseline dynamics with zero gradient shock or instability.

---

## 3. Computational Complexity Verification

Measured on Nvidia Tesla T4 GPU at full resolution ($512 \times 1024$, batch size 1):

| Metric | Baseline (`model.py`) | Novel IG-Skip (`model_novel.py`) | Overhead | Decision Threshold |
|---|:---:|:---:|:---:|:---:|
| **Parameters** | 26,975 | **27,281** | **+306 (+1.13%)** | $< +5.0\%$ |
| **THOP MACs ($512 \times 1024$)** | 488,087,676 | **491,518,588** | **+0.70%** | Minimal |
| **Estimated FLOPs** | 976,175,352 | **983,037,176** | **+0.70%** | Minimal |
| **Latency per Image** | 18.78 ms | **14.98 ms** | **-3.80 ms** | Real-time |
| **Throughput (FPS)** | 53.26 FPS | **66.74 FPS** | **+13.48 FPS** | $> 50$ FPS |

---

## 4. Completed 300-Epoch Benchmark Results

Evaluated on the full 1,299-image NightCity validation split using the best-loss checkpoints (Epoch 292 for baseline vs. Epoch 269 for novel IG-Skip):

### Overall Metrics Comparison:
| Metric | Baseline (300 Epochs) | Novel IG-Skip (300 Epochs) | Absolute Change | Relative Gain |
|---|:---:|:---:|:---:|:---:|
| **mIoU** | **26.36%** | **31.17%** | **+4.80%** | **+18.2% relative** |
| **Peak Validation mIoU** | 28.02% (epoch 290) | **31.63%** (epoch 234) | **+3.61%** | **+12.9% relative** |
| **Mean Dice Score** | 34.44% | **42.06%** | **+7.62%** | **+22.1% relative** |
| **Mean Pixel Accuracy** | 32.37% | **39.21%** | **+6.84%** | **+21.1% relative** |
| **Pixel Accuracy** | 82.15% | **82.06%** | -0.09% | Preserved |

### Full 19-Class Per-Class IoU Breakdown:
| Class Name | Baseline IoU | Novel IG-Skip IoU | Absolute Change | Impact |
|---|:---:|:---:|:---:|---|
| road | 84.64% | 84.90% | +0.26% | Preserved dominant category |
| sidewalk | 32.70% | 34.32% | +1.62% | Steady improvement |
| building | 74.36% | 74.46% | +0.10% | Preserved dominant category |
| wall | 32.28% | 34.24% | +1.96% | Boundary enhancement |
| fence | 28.94% | 31.95% | +3.01% | Distinct outline refinement |
| pole | 12.57% | 16.72% | +4.15% | Thin vertical structure recovery |
| **traffic light** | **0.00%** | **13.87%** | **+13.87%** | **Revived from zero (glare suppression)** |
| **traffic sign** | **16.51%** | **27.53%** | **+11.02%** | **Major small-object boost** |
| vegetation | 38.37% | 40.15% | +1.78% | Consistent gain |
| **terrain** | **1.90%** | **11.15%** | **+9.25%** | **Nearly 6x gain** |
| sky | 82.79% | 82.22% | -0.57% | Preserved dominant category |
| person | 28.98% | 27.42% | -1.55% | Minor variation |
| rider | 0.00% | 0.00% | +0.00% | Affected by known `Dubai_0013` anomaly |
| car | 59.30% | 59.59% | +0.29% | Preserved |
| **truck** | **4.80%** | **25.78%** | **+20.99%** | **Over 5x boost** |
| **bus** | **2.76%** | **13.38%** | **+10.62%** | **Nearly 5x boost** |
| train | 0.00% | 0.00% | +0.00% | Ultra-scarce (0.067% pixels) |
| motorcycle | 0.00% | 0.00% | +0.00% | Ultra-scarce (0.012% pixels) |
| **bicycle** | **0.00%** | **14.50%** | **+14.50%** | **Revived from zero** |

---

## 5. Visual Comparison Panels

High-resolution visual panels comparing Input Image, Ground Truth, Baseline, and Novel IG-Skip predictions are generated in `novelty/visual_comparisons/`:

- `comparison_Chicago_0001.png`: Traffic signal lights and foreground bus recovery.
- `comparison_Chicago_0033.png`: Bicycle segmentation recovery amidst headlight glare.
- `comparison_Chicago_0104.png`: Distant truck vehicle outline preservation.
- `comparison_Dubai_0064.png`: Urban nighttime road silhouette clarity.

---

## 6. Execution Instructions

### A. Train the Model
```bash
python novelty/train_novel.py \
    --data-root NightCity/data \
    --output-dir novelty/outputs \
    --epochs 300 \
    --learning-rate 0.01 \
    --batch-size 1 \
    --weighted-loss
```

### B. Run Inference & Generate Metrics
```bash
python novelty/inference_novel.py \
    --data-root NightCity/data \
    --checkpoint novelty/outputs/best_checkpoint.pt \
    --output-dir novelty/novelty_predictions \
    --split val
```

### C. Generate Visual Comparison Panels
```bash
python novelty/generate_visual_comparisons.py
```

### D. Generate Novelty Confusion Matrix Heatmap
```bash
python novelty/plot_confusion_matrix_novel.py
```
Outputs high-resolution row-normalized heatmap to `novelty/confusion_matrix_novel.png`.
