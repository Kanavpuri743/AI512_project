# Lightweight Nighttime Semantic Scene Parsing on NightCity

**Group No. 01**
- **Kanav Puri** (2023MCB1298) — *NightCity Dataset Lead*
- **Shaurya Anant** (2023CSB1313) — *Dark Zurich Dataset Lead*

---

## 📌 Executive Summary

This repository contains the complete implementation, 300-epoch baseline reproduction, quantitative failure analysis, and proposed research novelty for lightweight nighttime semantic segmentation on the **NightCity** dataset (4,297 high-resolution nighttime urban images).

### 🏆 Key Benchmark Results

| Metric | Baseline (`NightCity/model.py`) | **Proposed Novel IG-Skip (`novelty/model_novel.py`)** | Net Gain |
|---|:---:|:---:|:---:|
| **mIoU** | `26.36%` | **`31.17%`** | **`+4.80%` absolute gain** 🚀 |
| **Peak Validation mIoU** | `28.02%` (Epoch 290) | **`31.63%`** (Epoch 234) | **`+3.61%` peak gain** |
| **Mean Dice Score** | `34.44%` | **`42.06%`** | **`+7.62%` gain** |
| **Mean Pixel Accuracy** | `32.37%` | **`39.21%`** | **`+6.84%` gain** |
| **Pixel Accuracy** | `82.15%` | **`82.06%`** | **Preserved (-0.09%)** |
| **Parameters** | 26,975 | **27,281** | **+306 (+1.13% overhead)** |
| **Throughput (Tesla T4)** | 53.26 FPS | **66.74 FPS** | **Exceeds real-time baseline** |
| **Latency per Image** | 18.78 ms | **14.98 ms** | **-3.80 ms faster** |

---

## 🔬 The Proposed Research Novelty: IG-Skip

### 1. The Core Problem
Under extreme nighttime conditions, artificial light sources (headlights, high-beams, streetlamps) create blinding **glare halos**, while unlit regions form deep shadow voids. In the baseline Mamba U-Net, skip connections are implemented as simple unweighted additions (`Decoder + Encoder`). This allows high-frequency glare noise to bleed directly into decoder representations, causing small traffic participants and lights to be swallowed by the dominant background (`building` absorbed 77.2% of traffic lights and 65.7% of buses).

### 2. Illumination-Gated Skip Modulation (IG-Skip)
Instead of unweighted addition, **IG-Skip** adaptively gates encoder skip features using a normalized scene luminance map:
1. **Luminance Extraction:** $L(X) = 0.299\,R + 0.587\,G + 0.114\,B \in [0, 1]$.
2. **Spatial-Channel Gating:** Local glare transitions are filtered via a $3 \times 3$ spatial convolution and projected into channel-specific confidence gates:
   $$G_k = 2.0 \cdot \sigma\left(\text{Conv}_{1 \times 1}\left(\text{Conv}_{3 \times 3}(L_k)\right)\right) \in (0, 2)^{B \times C_k \times H_k \times W_k}$$
3. **Modulated Fusion:** $\text{Decoder Input}_k = \text{Decoder Feature}_k + \left(t_k \odot G_k\right)$.
4. **Identity Initialization:** Gating weights are initialized so that $G_k = 1.0$ at step 0, ensuring training begins from the stable baseline dynamics with zero gradient instability.
5. **Tail-Class Balanced Loss:** Smooth power reweighting $(N_{\text{median}} / N_c)^{0.25}$ assigns higher supervision penalties to rare objects (motorcycle 2.36x, rider 2.03x, bicycle 1.75x, traffic light 1.53x) without destabilizing frequent classes.

### 3. Key Per-Class Breakthroughs
- **Traffic Light:** Revived from **`0.00%` $\rightarrow$ `13.87%`** (+13.87%).
- **Bicycle:** Revived from **`0.00%` $\rightarrow$ `14.50%`** (+14.50%).
- **Truck:** Boosted by over 5x from **`4.80%` $\rightarrow$ `25.78%`** (+20.99%).
- **Bus:** Boosted by nearly 5x from **`2.76%` $\rightarrow$ `13.38%`** (+10.62%).
- **Traffic Sign:** Boosted from **`16.51%` $\rightarrow$ `27.53%`** (+11.02%).
- **Terrain:** Boosted from **`1.90%` $\rightarrow$ `11.15%`** (+9.25%).
- Dominant classes remained rock-solid: **Road (84.9%)**, **Building (74.5%)**, **Car (59.6%)**, **Sky (82.2%)**.

---

## 📁 Repository Structure

```text
AI_512/
├── dataset_notes.md                    # Exhaustive inspection notes, failure analysis, & research provenance
├── README.md                           # Main repository guide
│
├── NightCity/                          # Baseline implementation (pristine & untouched)
│   ├── model.py                        # Supplied 19-class Mamba U-Net architecture
│   ├── dataset.py                      # NightCity dataset loader & label mapping
│   ├── engine.py                       # Training & evaluation loop
│   ├── train.py                        # 300-epoch baseline training script
│   ├── inference.py                    # Baseline evaluation & THOP profiler
│   ├── analyze_failures.py             # Candidate extraction for weak classes
│   └── visualize_dataset.py            # Dataset visualization & class palette
│
├── novelty/                            # Proposed Research Novelty (IG-Skip)
│   ├── model_novel.py                  # Illumination-Gated Skip Modulation (IG-Skip) architecture
│   ├── engine_novel.py                 # Novel engine with class-weighted loss
│   ├── train_novel.py                  # 300-epoch novelty training script
│   ├── inference_novel.py              # Full validation inference & metrics evaluator
│   ├── plot_confusion_matrix_novel.py  # Confusion matrix heatmap visualizer
│   ├── confusion_matrix_novel.png      # Generated 19-class confusion matrix heatmap
│   ├── generate_visual_comparisons.py  # 4-panel visual comparison generator
│   ├── compare_results.py              # Baseline vs. Novel comparative analysis tool
│   ├── README_NOVELTY.md               # Detailed technical novelty documentation
│   ├── novelty_predictions/            # 1,299 predicted label/color maps & metrics.json
│   └── visual_comparisons/             # High-resolution 4-panel comparison images
│
├── nightcity_baseline_300/             # Baseline 300-epoch checkpoints & training log
├── nightcity_baseline_300_evaluation/  # Baseline validation predictions & metrics.json
└── failure_case_candidates/            # 21 visual failure candidate panels across 7 weak classes
```

---

## 🖼️ Visual Comparisons

High-resolution 4-panel comparison images (`[ Input | Ground Truth ] / [ Baseline | Novel IG-Skip ]`) are stored in `novelty/visual_comparisons/`:
- `comparison_Chicago_0001.png`: Traffic lights and foreground bus recovery.
- `comparison_Chicago_0033.png`: Bicycle segmentation recovery amidst strong brake light glare.
- `comparison_Chicago_0104.png`: Distant truck vehicle outline recovery.
- `comparison_Dubai_0064.png`: High-contrast nighttime road boundary refinement.

---

## 🚀 How to Run

### Environment Setup
```bash
python -m venv venv
venv\Scripts\activate   # On Windows (or source venv/bin/activate on Linux)
pip install torch torchvision timm thop pillow numpy
```

### 1. Run Baseline Inference
```bash
python NightCity/inference.py \
    --data-root NightCity/data \
    --checkpoint nightcity_baseline_300/best_checkpoint.pt \
    --output-dir baseline_predictions \
    --split val
```

### 2. Train Novel Model (IG-Skip)
```bash
python novelty/train_novel.py \
    --data-root NightCity/data \
    --output-dir novelty/outputs \
    --epochs 300 \
    --learning-rate 0.01 \
    --batch-size 1 \
    --weighted-loss
```

### 3. Run Novel Inference & Verification
```bash
python novelty/inference_novel.py \
    --data-root NightCity/data \
    --checkpoint novelty/outputs/best_checkpoint.pt \
    --output-dir novelty/novelty_predictions \
    --split val
```

### 4. Generate Comparative Visual Panels
```bash
python novelty/generate_visual_comparisons.py
```
