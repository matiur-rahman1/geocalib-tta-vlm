# GeoCalib-TTA: Debiased and Calibrated Cache Adaptation for Training-Free Vision-Language Pattern Recognition

[![Journal Status](https://img.shields.io/badge/Applied%20Intelligence-Under%20Review-orange)](https://link.springer.com/journal/10489)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--1525--2879-green)](https://orcid.org/0009-0002-1525-2879)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official reproducible PyTorch/OpenCLIP notebook, 300-DPI figures, and complete 120-block JSON benchmark archive for:

> **GeoCalib-TTA: Debiased and Calibrated Cache Adaptation for Training-Free Vision-Language Pattern Recognition Under Distribution Shift**  
> **Author:** MD Matiur Rahman (`matiurrahman1353@gmail.com`)  
> **Affiliation:** Department of Artificial Intelligence and Computer Science, Nantong University, Jiangsu, China  
> **Status:** Submitted to *Applied Intelligence* (Springer Nature, SCIE)

---

## Overview

Training-free test-time adaptation (TTA) methods such as TDA and DPE-TF adapt pretrained Vision-Language Models (VLMs) on streaming test images using positive and negative visual caches without backpropagation. Across **4 VLM backbones** (`CLIP-ViT-B/16`, `CLIP-ViT-B/32`, `OpenCLIP ConvNeXt-Base`, `Google SigLIP-ViT-B/16`), **6 public pattern recognition benchmarks** (`CIFAR-100-C`, `EuroSAT`, `DTD`, `Oxford-IIIT Pets`, `Flowers102`, `DermaMNIST`; 20,688 test images + `SVHN` OOD pool), and **5 stream seeds** (**120 paired blocks, 840 runs**), we uncover **cache-induced calibration collapse**: additive cache residuals systematically inflate centered logit norms from `17.76` (Zero-Shot Prompt Ensemble) to `19.86` (TDA) and `21.48` (DPE-TF), degrading Expected Calibration Error (ECE) and Negative Log-Likelihood (NLL) even when Top-1 accuracy improves.

**GeoCalib-TTA** is a single-pass, backpropagation-free framework built on three mathematically grounded mechanisms:
1. **Hub-Debias (Theorem 1):** KL-hubness-gated class-balanced marginal logit debiasing that corrects hubness collapse under shifted or imbalanced streams while shutting off automatically (`w_hub -> 0`) on balanced datasets.
2. **Text-Anchored Geodesic Trust-Region Cache:** Margin-verified spherical cache admission anchored to normalized text prototypes, preventing noisy pseudo-labels and out-of-distribution (OOD) outliers from poisoning cached slots.
3. **Disagreement-Contracted Norm-Ball Projection (Theorem 2):** Bounds adapted centered logit norms by the baseline norm contracted under zero-shot/cache disagreement, verified empirically to a maximum bound violation of `9.44e-7` across all 120 streams (`4.67e-13` analytically).

---

## Summary of Main Results (120 Paired Blocks Across 4 VLMs x 6 Datasets x 5 Seeds)

| Method | Acc (%) | Macro-F1 (%) | ECE (↓) | NLL (↓) | Brier (↓) | AURC x10³ (↓) | Mean `||z||₂` | Adapt (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot (1-Tpl) | 49.75 | 46.73 | 0.1277 | 1.9548 | 0.6417 | 338.53 | 18.03 | 0.001 |
| Prompt-Ens (7-Tpl) | 51.19 | 47.72 | 0.1228 | 1.8197 | 0.6255 | 324.04 | 17.76 | 0.001 |
| **Hub-Debias ZS (Ours)** | **51.60** | **48.64** | 0.1154 | **1.7938** | **0.6163** | **322.43** | 17.76 | **0.136** |
| TDA (CVPR 2024) | 51.40 | 48.33 | 0.1458 | 2.0738 | 0.6524 | 327.68 | 19.86 | 0.148 |
| DPE-TF (NeurIPS 2024) | 43.54 | 35.32 | 0.2892 | 2.9433 | 0.8285 | 387.22 | 21.48 | 0.103 |
| TDA + NormCalib (Ours) | 51.40 | 48.33 | **0.1103** | 1.8761 | 0.6231 | 326.41 | 17.75 | 0.149 |
| **GeoCalib-TTA (Ours)** | 51.12 | 48.01 | 0.1159 | 1.8506 | 0.6215 | 327.62 | **16.96** | 0.488 |

### Key Highlights
- **Standalone Hub-Debias ZS:** Ranks **#1 overall** across 120 paired blocks (Friedman `p < 1e-38` across all metrics) in Accuracy (`51.60%`), Macro-F1 (`48.64%`), Brier (`0.6163`), NLL (`1.7938`), and AURC (`322.43`) at `0.136 ms/image` overhead, beating 8-view `Zero (NeurIPS 2024)` at **7.5x lower total latency** (`8.11 ms` vs. `63.8 ms`).
- **Calibration Recovery Over TDA:** Full `GeoCalib-TTA` reduces TDA ECE from `0.1458` to `0.1159` (`p_holm = 6.20e-7`) and NLL from `2.0738` to `1.8506` (`p_holm = 9.29e-12`), and outperforms `TDA+NormCalib` on NLL (`p_holm = 0.0125`).
- **Backbone, Fine-Grained & Burst Leadership:** Leads all methods on `SigLIP-ViT-B/16` (`58.57%` Acc, `1.5767` NLL), `Flowers102` (`71.71%` Acc, `0.0454` ECE, `97.80` AURC), `OxfordPets` (`88.92%` Acc, `20.76` AURC), and non-stationary Dirichlet bursts (`beta = 0.1 / 0.5`).
- **Zero CLIP OOD Cache Poisoning & 8/8 OOD AUROC Wins:** Under `20%` SVHN stream contamination, GeoCalib-TTA achieves **`0.0%` OOD cache admission** across all 4 CLIP datasets (vs. `1.8%-7.4%` for TDA) and ranks #1 on **8/8 OOD detection benchmarks** (`88.9%-100.0%` AUROC).

---

## Visual Results from the Paper

### 1. GeoCalib-TTA Framework Overview
![GeoCalib-TTA Architecture](figures/fig0_geocalib_tta_architecture.png)

### 2. Accuracy vs. Calibration Pareto Frontier & Logit-Norm Collapse
![Accuracy vs ECE Pareto](figures/fig1_acc_ece_pareto.png)

### 3. Multi-Dataset and Multi-Backbone Generalization (4 VLMs x 6 Benchmarks)
![Multi-Dataset Multi-Backbone](figures/fig2_multidataset_multibackbone.png)

### 4. Reliability Diagrams and Selective Risk-Coverage Curves (AURC)
![Reliability and Risk Coverage](figures/fig3_reliability_and_risk_coverage.png)

### 5. Non-Stationary Dirichlet Bursts and 20% SVHN OOD Contamination Stress Test
![Non-Stationary and OOD Stress](figures/fig4_nonstationary_and_ood_stress.png)

### 6. Online Adaptive Conformal Inference (ACI) Under Distribution Shift
![Online Conformal ACI](figures/fig5_online_conformal_aci.png)

### 7. Controlled Component Ablations and Hyperparameter Sensitivity
![Ablation and Sensitivity](figures/fig6_ablation_and_sensitivity.png)

### 8. Online Streaming Dynamics and Latency Pareto Frontier
![Streaming Dynamics and Latency](figures/fig7_streaming_dynamics_and_latency.png)

---

## Quick Reproduction

All seven public benchmark datasets (`CIFAR-100`, `EuroSAT`, `DTD`, `Oxford-IIIT Pets`, `Flowers102`, `DermaMNIST`, and `SVHN`) are downloaded automatically by `torchvision`, `medmnist`, and Hugging Face `datasets` when running the notebook.

```bash
pip install -r requirements.txt
```

Run `code/Kaggle_GeoCalib_TTA_v2_Final.ipynb` on a single NVIDIA Tesla T4 or P100 GPU (16 GB VRAM). Full execution covering feature extraction, all 5 experiments (120 paired blocks + Dirichlet bursts + 20% SVHN OOD + online ACI + ablations/sensitivity), statistical tests, and figure generation completes in roughly 17 minutes.

---

## Repository Structure

```text
├── code/
│   └── Kaggle_GeoCalib_TTA_v2_Final.ipynb   # End-to-end reproducible GPU experiment notebook
├── results/
│   ├── paper5_geocalib_tta_results.json     # Full 120-block JSON results & statistical tests
│   └── backbone_meta.json                   # Backbone parameters, scales & GPU latency metadata
├── figures/
│   ├── fig0_geocalib_tta_architecture.png   # Framework architecture diagram
│   ├── fig1_acc_ece_pareto.png              # Accuracy vs. ECE Pareto & logit-norm collapse
│   ├── fig2_multidataset_multibackbone.png  # 4 VLMs x 6 benchmarks comparison
│   ├── fig3_reliability_and_risk_coverage.png
│   ├── fig4_nonstationary_and_ood_stress.png
│   ├── fig5_online_conformal_aci.png
│   ├── fig6_ablation_and_sensitivity.png
│   └── fig7_streaming_dynamics_and_latency.png
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Citation

```bibtex
@article{rahman2026geocalib,
  title   = {GeoCalib-TTA: Debiased and Calibrated Cache Adaptation for Training-Free Vision-Language Pattern Recognition Under Distribution Shift},
  author  = {Rahman, MD Matiur},
  journal = {Applied Intelligence},
  year    = {2026},
  note    = {Under review}
}
```
