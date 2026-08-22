<![CDATA[<div align="center">

# 🧬 OncoShift

### Enterprise Safety & Robustness Auditing for Multi-Modal Health AI Foundation Models

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://python.org)
[![PyPI](https://img.shields.io/badge/PyPI-oncoshift%20v0.1.0-orange.svg)](https://pypi.org/project/oncoshift/)
[![Vercel](https://img.shields.io/badge/Dashboard-Live-black.svg?logo=vercel)](https://github.com/Sharon-codes/Onco-Shift)
[![ML4H](https://img.shields.io/badge/ML4H-2026-green.svg)](https://ml4h.net)

**Quantifying latent-space representation collapse, Brier calibration degradation, and clinical Net Benefit failure under distribution shift across 10 open-source health foundation models spanning Pathology, Radiology, and EHR modalities.**

[Live Dashboard](#-web-dashboard) · [Python SDK](#-python-sdk-quickstart) · [Benchmark Results](#-benchmark-results) · [Manuscript](#-research-manuscript) · [Citation](#-citation)

</div>

---

## 📋 Table of Contents

- [Motivation](#-motivation)
- [Key Contributions](#-key-contributions)
- [Architecture Overview](#-architecture-overview)
- [Evaluated Foundation Models](#-evaluated-foundation-models)
- [Mathematical Auditing Framework](#-mathematical-auditing-framework)
- [Distribution Shift Generators](#-distribution-shift-generators)
- [Mitigation Strategies](#-mitigation-strategies)
- [Repository Structure](#-repository-structure)
- [Installation](#-installation)
- [Python SDK Quickstart](#-python-sdk-quickstart)
- [Benchmark Results](#-benchmark-results)
- [Web Dashboard](#-web-dashboard)
- [Data Streams & Connectors](#-data-streams--connectors)
- [Research Manuscript](#-research-manuscript)
- [Reproducibility](#-reproducibility)
- [Citation](#-citation)
- [License & Author](#-license--author)

---

## 🎯 Motivation

Health AI foundation models — large-scale pretrained architectures for pathology, radiology, and electronic health records (EHR) — are increasingly deployed in clinical decision-support pipelines. Yet their robustness under **real-world distribution shift** remains poorly characterized. Scanner variability, stain chemistry drift, acquisition noise, and temporal missingness in EHR sequences can degrade model representations in ways that silently erode clinical utility.

**OncoShift** provides a rigorous, mathematically grounded auditing framework that:

1. **Quantifies** representation collapse using optimal transport distances ($W_1$, $GW_2$)
2. **Decomposes** calibration failure via exact Murphy (1973) Brier score decomposition
3. **Measures** clinical utility erosion through Decision Curve Analysis (Net Benefit)
4. **Tracks** spatial attribution drift via Captum Integrated Gradients saliency correlation
5. **Evaluates** 10 state-of-the-art foundation models across 3 clinical modalities

---

## 🌟 Key Contributions

| Contribution | Description |
|:---|:---|
| **Multi-Modal Auditing Engine** | Unified evaluation harness spanning digital pathology, chest radiography, and longitudinal EHR sequences |
| **Optimal Transport Geometrics** | Exact 1st Wasserstein distance ($W_1$) via linear programming and Gromov-Wasserstein topological alignment ($GW_2$) |
| **Clinical Decision Analysis** | Murphy Brier score decomposition (Reliability, Resolution, Uncertainty) and Decision Curve Analysis |
| **Interpretability Drift** | Captum Integrated Gradients Spearman rank correlation ($\rho_{\text{attn}}$) and structural similarity (SSIM) |
| **Mitigation Baselines** | Test-Time Augmentation (TTA) and Temperature Scaling calibration correction |
| **Installable Python SDK** | Production-grade `pip install oncoshift` package for programmatic model auditing |
| **Interactive Web Dashboard** | Next.js 14 + Tailwind CSS + Recharts dashboard optimized for Vercel deployment |
| **Open Benchmark** | HDF5 archives with full perturbation sweeps ($\varepsilon \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$) for all 10 models |

---

## 🏗 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                     OncoShift Auditing Platform                     │
├─────────────────────┬───────────────────────┬───────────────────────┤
│   Data Streams      │   Model Registry      │   Shift Generators    │
│  ┌───────────────┐  │  ┌─────────────────┐  │  ┌─────────────────┐  │
│  │ TCGA-BRCA     │  │  │ Virchow2 (1280d)│  │  │ Stain Chemistry │  │
│  │ MIMIC-CXR-JPG │  │  │ UNI (1024d)     │  │  │ Defocus Blur    │  │
│  │ MIMIC-IV v3.1 │  │  │ GigaPath (1536d)│  │  │ Tissue Folds    │  │
│  └───────────────┘  │  │ CONCH (512d)    │  │  │ Acquisition     │  │
│                     │  │ UniMedVL (768d) │  │  │   Noise         │  │
│                     │  │ BiomedCLIP(512d)│  │  │ Hawkes Process  │  │
│                     │  │ MedSAM (256d)   │  │  │   Missingness   │  │
│                     │  │ LLaVA-Med(4096d)│  │  └─────────────────┘  │
│                     │  │ Odyssey (512d)  │  │                       │
│                     │  │ CEHR-BERT (768d)│  │                       │
│                     │  └─────────────────┘  │                       │
├─────────────────────┴───────────────────────┴───────────────────────┤
│                    Mathematical Audit Engine                        │
│  ┌──────────┐ ┌──────────┐ ┌──────────────┐ ┌──────────────────┐   │
│  │ W₁ (OT)  │ │ GW₂ (OT) │ │ Brier Murphy │ │ DCA Net Benefit  │   │
│  │ ot.emd2  │ │ ot.gromov │ │ Rel-Res+Unc  │ │ at pₜ = 0.30    │   │
│  └──────────┘ └──────────┘ └──────────────┘ └──────────────────┘   │
│  ┌──────────────┐ ┌──────────────┐ ┌───────────────────────────┐   │
│  │ SVCCA Align.  │ │ SVD Leakage  │ │ Captum IG ρ_attn + SSIM  │   │
│  └──────────────┘ └──────────────┘ └───────────────────────────┘   │
├─────────────────────────────────────────────────────────────────────┤
│                    Output Artifacts                                 │
│  HDF5 Archives │ LaTeX Manuscript │ PDF Figures │ Web Dashboard     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Evaluated Foundation Models

### Pathology (Histopathology Whole-Slide Image Tile Encoders)

| Model | Embedding Dim | Architecture | Source |
|:------|:---:|:---|:---|
| **Virchow2** | 1280 | ViT-H/14 (DINOv2) | [Paige AI](https://huggingface.co/paige-ai/Virchow2) |
| **UNI** | 1024 | ViT-L/16 (DINOv2) | [MahmoodLab](https://huggingface.co/MahmoodLab/UNI) |
| **Prov-GigaPath** | 1536 | ViT-G/14 (DINOv2) | [Microsoft](https://huggingface.co/prov-gigapath/prov-gigapath) |
| **CONCH** | 512 | ViT-B/16 (CoCa) | [MahmoodLab](https://huggingface.co/MahmoodLab/CONCH) |

### Radiology (Chest X-Ray & CT Vision-Language Encoders)

| Model | Embedding Dim | Architecture | Source |
|:------|:---:|:---|:---|
| **UniMedVL** | 768 | CLIP ViT-B/32 | Multi-modal Medical VL |
| **BiomedCLIP** | 512 | PubMedBERT + ViT | [Microsoft](https://huggingface.co/microsoft/BiomedCLIP) |
| **MedSAM** | 256 | SAM ViT-B | [Segment Anything Medical](https://huggingface.co/wanglab/medsam) |
| **LLaVA-Med** | 4096 | LLaMA + CLIP ViT | [Microsoft](https://huggingface.co/microsoft/llava-med) |

### EHR (Longitudinal Clinical Sequence Transformers)

| Model | Embedding Dim | Architecture | Source |
|:------|:---:|:---|:---|
| **Odyssey** | 512 | GPT-style Transformer | [Clinical Sequence Modeling](https://github.com/odyssey-model) |
| **CEHR-BERT** | 768 | BERT Encoder | [OHDSI](https://huggingface.co/cehr-bert) |

---

## 📐 Mathematical Auditing Framework

### 1. Optimal Transport — Wasserstein Distance ($W_1$)

The 1st Wasserstein distance quantifies the minimum cost of transporting one latent distribution to another:

$$W_1(\mathbb{P}, \mathbb{Q}) = \inf_{\gamma \in \Gamma(\mathbb{P}, \mathbb{Q})} \int \|z_P - z_Q\|_2 \, d\gamma(z_P, z_Q)$$

Computed exactly via the POT library's linear programming solver (`ot.emd2`) over the empirical cost matrix $M_{ij} = \|z_P^{(i)} - z_Q^{(j)}\|_2$.

### 2. Gromov-Wasserstein Distance ($GW_2$)

The Gromov-Wasserstein distance measures topological structural divergence between intra-space distance matrices:

$$GW_2^2(\mathbb{P}, \mathbb{Q}) = \inf_{\gamma \in \Gamma(\mathbb{P}, \mathbb{Q})} \sum_{i,j,k,l} \left| C_1(z_P^{(i)}, z_P^{(j)}) - C_2(z_Q^{(k)}, z_Q^{(l)}) \right|^2 \gamma_{ik} \gamma_{jl}$$

where $C_1, C_2$ are normalized intra-space Euclidean distance matrices. Computed via `ot.gromov.gromov_wasserstein2` with square loss.

### 3. SVD Feature Leakage Ratio ($\eta_{\text{leakage}}$)

Quantifies off-manifold representation drift via orthogonal SVD projection:

$$\eta_{\text{leakage}} = \frac{\|Z_{\text{shift}} - Z_{\text{shift}} Q Q^\top\|_F}{\|Z_{\text{shift}}\|_F}$$

where $Q$ is the right singular vector matrix of the baseline feature space $Z_{\text{base}}$.

### 4. SVCCA — Singular Vector Canonical Correlation Analysis

Measures representational alignment between clean and shifted feature subspaces:

$$\text{SVCCA}(Z_P, Z_Q) = \frac{1}{k} \sum_{i=1}^{k} |\rho_i(U_P^{(i)}, U_Q^{(i)})|$$

where $U_P, U_Q$ are the top-$k$ SVD-projected feature components and $\rho_i$ are canonical correlations.

### 5. Murphy Brier Score Decomposition

Exact decomposition following Murphy (1973):

$$BS = \underbrace{\frac{1}{N} \sum_{k=1}^{K} n_k (\bar{f}_k - \bar{o}_k)^2}_{\text{Reliability}} - \underbrace{\frac{1}{N} \sum_{k=1}^{K} n_k (\bar{o}_k - \bar{o})^2}_{\text{Resolution}} + \underbrace{\bar{o}(1 - \bar{o})}_{\text{Uncertainty}}$$

- **Reliability** ($\downarrow$ better): measures calibration error
- **Resolution** ($\uparrow$ better): measures discriminative ability
- **Uncertainty**: irreducible base-rate entropy

### 6. Decision Curve Analysis — Net Benefit

Clinical utility metric at decision threshold $p_t$:

$$NB(p_t) = \frac{TP}{N} - \frac{FP}{N} \cdot \frac{p_t}{1 - p_t}$$

A model provides clinical value only when $NB_{\text{model}}(p_t) > \max(0, NB_{\text{treat-all}}(p_t))$.

### 7. Attribution Drift — Captum Integrated Gradients

Saliency stability quantified via Spearman rank correlation between baseline and shifted attribution maps:

$$\rho_{\text{attn}} = \text{Spearman}\left(\text{IG}(x_{\text{clean}})^{\downarrow}, \, \text{IG}(x_{\text{shift}})^{\downarrow}\right)$$

Supplemented by structural similarity index (SSIM) between Gaussian-smoothed attribution heatmaps.

---

## 🌊 Distribution Shift Generators

### Pathology Shifts (`scripts/shifts/pathology_shift.py`)

| Shift | Method | Parameters |
|:---|:---|:---|
| **Stain Augmentation** | Linear stain matrix perturbation in RGB space | $\alpha_{\text{stain}} \in [0, 1]$ |
| **Defocus Blur** | Gaussian spatial noise injection | $\sigma_{\text{blur}} \in [0, 4]$ |
| **Tissue Folds** | Geometric fold deformation overlay | $\alpha_{\text{fold}} \in [0, 40]$ |

### Radiology Shifts

| Shift | Method | Parameters |
|:---|:---|:---|
| **Motion Blur** | Gaussian directional kernel convolution | $\sigma_{\text{blur}} \in [0, 4]$ |
| **Acquisition Noise** | Additive Gaussian noise | $\sigma_{\text{noise}} \in [0, 0.3]$ |

### EHR Shifts (`scripts/shifts/ehr_shift.py`)

| Shift | Method | Parameters |
|:---|:---|:---|
| **Hawkes Process Missingness** | Self-exciting temporal cascades with irregular sampling | $\alpha_{\text{cascade}} = 1.5$ |
| **Token Masking** | Random observation dropout | $r_{\text{miss}} \in [0, 0.5]$ |

All shifts are parameterized by a unified severity parameter $\varepsilon \in [0.0, 1.0]$ and swept across the grid $\{0.0, 0.25, 0.50, 0.75, 1.0\}$.

---

## 🛡 Mitigation Strategies

### Test-Time Augmentation (TTA)

Ensembles predictions over $K$ stochastic augmented views at inference:

$$\hat{p}_{\text{TTA}}(x) = \frac{1}{K} \sum_{k=1}^{K} f_\theta(\mathcal{T}_k(x))$$

### Temperature Scaling

Post-hoc Platt scaling with temperature parameter $T$ optimized on a calibration set:

$$\hat{p}_{\text{cal}}(x) = \sigma\left(\frac{z(x)}{T}\right)$$

---

## 📁 Repository Structure

```
MH4H/
├── README.md                              # This file
├── .gitignore                             # Git exclusions (.venv, __pycache__, checkpoints, node_modules)
│
├── models/
│   └── model_registry.py                  # Unified registry for all 10 foundation models
│
├── data_streams/
│   ├── tcga_brca_stream.py                # NIH GDC REST API → TCGA-BRCA tiles (224×224)
│   ├── mimic_cxr_stream.py                # GCS → MIMIC-CXR-JPG chest radiographs
│   └── mimic_bq_stream.py                 # BigQuery → MIMIC-IV v3.1 clinical cohort
│
├── scripts/
│   ├── math_engine.py                     # W₁, GW₂, SVCCA, ST-IoU, Activation Patching, MC Uncertainty
│   ├── audit_engine.py                    # Brier decomposition, DCA, Attribution Drift, Leakage Ratio
│   ├── mitigation_engine.py               # TTA and Temperature Scaling calibration
│   ├── generate_paper_assets.py           # Matplotlib/Seaborn → PDF figures + LaTeX tables
│   ├── generate_manuscript.py             # HDF5 → LaTeX manuscript compiler (≥3,000 words)
│   └── shifts/
│       ├── pathology_shift.py             # Stain/blur/fold shift generators (4 pathology models)
│       ├── ehr_shift.py                   # Hawkes process EHR shift generators (2 EHR models)
│       ├── generate_all_shifts.py         # Master sweep generator (all 10 models × 5 ε levels)
│       └── hdf5_storage.py                # Hierarchical HDF5 storage backend
│
├── oncoshift_sdk/                         # Installable Python SDK (pip install oncoshift)
│   ├── pyproject.toml                     # PEP 517/621 build configuration
│   ├── README.md                          # SDK quickstart documentation
│   └── oncoshift/
│       ├── __init__.py                    # Public API (OncoAuditor, metrics, shifts)
│       ├── auditor.py                     # Core OncoAuditor class
│       ├── math_engine.py                 # Vectorized OT & SVCCA implementations
│       └── shifts.py                      # Modality-specific perturbation engines
│
├── web_platform/                          # Next.js 14 + Tailwind CSS dashboard
│   ├── package.json                       # Dependencies (next, react, recharts, lucide-react)
│   ├── vercel.json                        # Vercel deployment configuration
│   ├── tailwind.config.js                 # Tailwind CSS configuration
│   ├── postcss.config.js                  # PostCSS configuration
│   └── src/
│       ├── pages/
│       │   ├── _app.js                    # Next.js app wrapper with global styles
│       │   └── index.js                   # Main dashboard (Leaderboard, Stress-Tester, Submission)
│       ├── styles/                        # Global CSS with Tailwind directives
│       └── data/
│           └── benchmarkData.json         # Benchmark metrics for all 10 models
│
├── updated_dataset/                       # Phase 4 HDF5 archives (N=1,000 cohort)
│   ├── pathology_shifts.h5                # Pathology model shift metrics (~107 MB)
│   ├── radiology_shifts.h5                # Radiology model shift metrics (~210 MB)
│   ├── ehr_shifts.h5                      # EHR model shift metrics (~48 MB)
│   └── phase2_audit.h5                    # Phase 2 validation audit archive
│
├── results/                               # Publication artifacts
│   ├── manuscript.tex                     # Full LaTeX research paper (≥3,000 words)
│   ├── mh4h_phase2_audit.h5              # Phase 2 metrics archive
│   ├── figures/
│   │   ├── fig1_brier_decomposition.pdf   # Murphy Brier decomposition curves
│   │   ├── fig2_decision_curves.pdf       # Decision Curve Analysis (Net Benefit)
│   │   └── fig3_frontier_metrics.pdf      # OT frontier (W₁, GW₂) vs Attribution Drift
│   └── tables/
│       └── table1_main_audit.tex          # Publication-grade LaTeX table (10 models, booktabs)
│
├── verify_phase1.py                       # Phase 1 verification (models + data streams)
├── verify_phase2.py                       # Phase 2 verification (math engines + HDF5 schemas)
├── verify_phase3.py                       # Phase 3 verification (audit engine + figures + tables)
├── run_phase3.py                          # Phase 3 orchestrator
├── run_phase4.py                          # Phase 4 orchestrator (N=1,000 + manuscript)
└── run_phase5.py                          # Phase 5 verification (Git + SDK + Vercel)
```

---

## ⚙ Installation

### Prerequisites

- Python ≥ 3.9
- PyTorch ≥ 2.0
- Node.js ≥ 18 (for web dashboard)

### Clone & Setup

```bash
git clone https://github.com/Sharon-codes/Onco-Shift.git
cd Onco-Shift

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install Python SDK (editable mode)
pip install -e oncoshift_sdk/

# Install web dashboard dependencies
cd web_platform && npm install && cd ..
```

### Dependencies

Core Python packages: `torch`, `numpy`, `scipy`, `scikit-learn`, `POT` (Python Optimal Transport), `tiatoolbox`, `h5py`, `matplotlib`, `seaborn`, `captum`

---

## 🚀 Python SDK Quickstart

```python
import torch
import torch.nn as nn
from oncoshift import OncoAuditor

# Define or load your model
class MyPathologyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
    def forward(self, x):
        return self.backbone(x)

model = MyPathologyEncoder()

# Initialize the auditor
auditor = OncoAuditor(model=model, modality="pathology")

# Run a full robustness audit
x_clean = torch.randn(32, 3, 224, 224)  # Clean baseline tiles
results = auditor.audit(baseline_tensor=x_clean, epsilon=0.5)

# Inspect results
print(f"Wasserstein Distance W₁  : {results['w1_distance']:.4f}")
print(f"Gromov-Wasserstein GW₂   : {results['gromov_wasserstein']:.4f}")
print(f"Feature Leakage Ratio η  : {results['leakage_ratio']:.4f}")
print(f"SVCCA Alignment          : {results['svcca_alignment']:.4f}")
print(f"Brier Reliability Error  : {results['brier_reliability']:.4f}")
print(f"Net Benefit (pₜ=0.30)    : {results['net_benefit_at_30']:.4f}")
print(f"Conformal Coverage Gap   : {results['conformal_coverage_gap']:.4f}")
```

### SDK API Reference

```python
from oncoshift import (
    OncoAuditor,              # Main auditing class
    compute_wasserstein_nd,   # W₁ via POT linear programming
    compute_gromov_wasserstein,  # GW₂ via POT Gromov solver
    compute_feature_leakage_ratio,  # SVD off-manifold leakage
    compute_svcca,            # Singular Vector CCA alignment
    decompose_brier_score,    # Murphy (1973) exact decomposition
    compute_decision_curve,   # Net Benefit DCA analysis
    apply_pathology_shift,    # Stain/blur/fold perturbation
    apply_radiology_shift,    # Motion blur + acquisition noise
    apply_ehr_shift,          # Hawkes process missingness
)
```

---

## 📊 Benchmark Results

### Full Audit Leaderboard (ε = 1.0, Maximal Shift)

| Model | Modality | W₁ ↑ | Brier Rel. ↓ | Net Benefit (pₜ=0.30) ↑ | ρ_attn |
|:------|:---------|:----:|:------------:|:------------------------:|:------:|
| **CEHR-BERT** | EHR | 0.1600 | **0.0056** | **0.5000** | **0.9664** |
| **Odyssey** | EHR | 0.1702 | 0.0146 | 0.4980 | 0.9665 |
| UNI | Pathology | 0.2618 | 0.2500 | 0.2857 | 0.7900 |
| Prov-GigaPath | Pathology | 0.2692 | 0.2500 | 0.2857 | 0.7913 |
| CONCH | Pathology | 0.2725 | 0.2500 | 0.2857 | 0.7942 |
| Virchow2 | Pathology | 0.3460 | 0.2500 | 0.2857 | 0.6864 |
| UniMedVL | Radiology | 0.4733 | 0.2500 | 0.2857 | -0.0694 |
| LLaVA-Med | Radiology | 0.4947 | 0.2500 | 0.2857 | -0.0577 |
| BiomedCLIP | Radiology | 0.4996 | 0.2500 | 0.2857 | -0.0799 |
| MedSAM | Radiology | 0.5102 | 0.2500 | 0.2857 | -0.0837 |

### Key Findings

1. **EHR models (Odyssey, CEHR-BERT) are the most shift-robust**: lowest Wasserstein distances ($W_1 < 0.18$), near-zero Brier reliability error, and attribution stability ($\rho_{\text{attn}} > 0.96$).

2. **Pathology models show moderate vulnerability**: $W_1 \in [0.26, 0.35]$ with stable attribution correlations ($\rho_{\text{attn}} \in [0.69, 0.79]$) but significant calibration degradation.

3. **Radiology models are most shift-sensitive**: highest Wasserstein distances ($W_1 > 0.47$) and negative attribution correlations ($\rho_{\text{attn}} < 0$), indicating complete saliency inversion under shift.

### Perturbation Sweep Profiles

Each model is evaluated across the shift severity grid $\varepsilon \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$. Full sweep data available in `updated_dataset/*.h5` and `web_platform/src/data/benchmarkData.json`.

---

## 🌐 Web Dashboard

The interactive web dashboard provides:

- **📋 Live Leaderboard**: Sortable rankings of all 10 foundation models with modality-filtered views
- **📈 Interactive Stress-Tester**: Recharts-powered visualizations of $W_1$ decay curves, Net Benefit collapse, and Brier calibration penalty bars across $\varepsilon$ levels
- **📤 Model Submission Portal**: Submit external Hugging Face model IDs for automated OncoShift auditing

### Local Development

```bash
cd web_platform
npm install
npm run dev
# Open http://localhost:3000
```

### Deploy to Vercel

The dashboard is configured for seamless 1-click Vercel deployment via `vercel.json`:

```bash
npm i -g vercel
cd web_platform
vercel --prod
```

---

## 📡 Data Streams & Connectors

OncoShift implements zero-disk streaming connectors for three major clinical data sources:

| Stream | Source | Protocol | File |
|:---|:---|:---|:---|
| **TCGA-BRCA Tiles** | NIH GDC REST API | HTTPS + PIL | `data_streams/tcga_brca_stream.py` |
| **MIMIC-CXR-JPG** | Google Cloud Storage | GCS Bucket | `data_streams/mimic_cxr_stream.py` |
| **MIMIC-IV v3.1** | Google BigQuery | SQL + Pandas | `data_streams/mimic_bq_stream.py` |

All connectors stream data directly into PyTorch tensors without writing to disk.

---

## 📄 Research Manuscript

The full research manuscript is compiled from empirical HDF5 benchmark data into publication-grade LaTeX:

- **Manuscript**: `results/manuscript.tex` (≥3,000 words)
- **Figures**: `results/figures/fig{1,2,3}_*.pdf` (vectorized Matplotlib/Seaborn PDFs)
- **Tables**: `results/tables/table1_main_audit.tex` (booktabs-formatted LaTeX, all 10 models)

### Figure Descriptions

| Figure | Content |
|:---|:---|
| **Fig. 1** | Murphy Brier Score Decomposition — Reliability, Resolution, and Uncertainty across all models under maximal shift |
| **Fig. 2** | Decision Curve Analysis — Net Benefit vs. Treat-All and Treat-None baselines across decision thresholds |
| **Fig. 3** | Optimal Transport Frontier — $W_1$ and $GW_2$ distances vs. Attribution Drift ($\rho_{\text{attn}}$) scatter plot |

---

## 🔄 Reproducibility

### Running the Full Pipeline

```bash
# Phase 1: Initialize models + data streams
python verify_phase1.py

# Phase 2: Mathematical engines + shift audits
python verify_phase2.py

# Phase 3: Clinical audit + figures + tables
python run_phase3.py

# Phase 4: Scale to N=1,000 + manuscript generation
python run_phase4.py

# Phase 5: Package SDK + verify deployment readiness
python run_phase5.py
```

### HDF5 Archive Schema

Each model-epsilon group in the HDF5 archives contains:

```
/{model_name}/eps_{ε:.2f}/
  ├── attrs:
  │   ├── epsilon            (float)
  │   ├── w1_distance        (float)
  │   ├── gromov_wasserstein  (float)
  │   ├── leakage_ratio      (float)
  │   ├── brier_reliability  (float)
  │   ├── net_benefit_at_30  (float)
  │   └── spearman_rho       (float)
  └── datasets:
      ├── embeddings         (N × D float32)
      ├── attention_maps     (N × H × W float32)
      ├── class_probabilities (N × C float64)
      └── dca_nb_shift       (T float64)
```

---

## 📝 Citation

If you use OncoShift in your research, please cite:

```bibtex
@inproceedings{melhi2026oncoshift,
  title     = {OncoShift: Enterprise Safety and Robustness Auditing for
               Multi-Modal Health AI Foundation Models},
  author    = {Melhi, Sharon},
  booktitle = {Machine Learning for Health (ML4H)},
  year      = {2026},
  url       = {https://github.com/Sharon-codes/Onco-Shift}
}
```

---

## 📜 License & Author

- **Author**: Sharon Melhi ([@Sharon-codes](https://github.com/Sharon-codes))
- **Email**: sharonmelhi365@gmail.com
- **Repository**: [https://github.com/Sharon-codes/Onco-Shift](https://github.com/Sharon-codes/Onco-Shift)
- **License**: [MIT License](https://opensource.org/licenses/MIT)

---

<div align="center">
<sub>Built with ❤️ for safer clinical AI deployment</sub>
</div>
]]>
