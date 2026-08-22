# OncoShift Python SDK (`oncoshift`)

[![PyPI Version](https://img.shields.io/badge/pypi-v0.1.0-blue.svg)](https://github.com/Sharon-codes/Onco-Shift)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**OncoShift** is a multi-modal health AI foundation model safety and robustness auditing engine designed for high-stakes clinical oncology applications.

---

## Installation

```bash
pip install oncoshift
# Or install locally in editable mode:
pip install -e oncoshift_sdk/
```

---

## Quickstart

```python
import torch
from oncoshift import OncoAuditor

# Initialize auditor for a pathology or radiology backbone
auditor = OncoAuditor(model=my_foundation_model, modality="pathology")

# Run robustness audit on baseline vs. shifted input tensors
results = auditor.audit(baseline_tensor=x_clean, shifted_tensor=x_shifted)

print(f"Wasserstein Distance W_1 : {results['w1_distance']:.4f}")
print(f"Gromov-Wasserstein GW_2  : {results['gromov_wasserstein']:.4f}")
print(f"Brier Reliability Error : {results['brier_reliability']:.4f}")
print(f"Net Benefit (at pt=0.30) : {results['net_benefit_at_30']:.4f}")
```

---

## Core Features

- **Optimal Transport Geometrics**: Exact 1st Wasserstein distance ($W_1$) via linear programming (`ot.emd2`) and Gromov-Wasserstein topological alignment ($GW_2$).
- **Clinical Utility Analysis**: Exact Brier Score Murphy decomposition (Reliability, Resolution, Uncertainty) and Decision Curve Analysis (Net Benefit).
- **Attribution Drift Monitoring**: Integrated Gradients saliency rank correlation ($\rho_{\text{attn}}$) with Gaussian spatial smoothing.
- **Multi-Modal Shift Generators**: Perturbation engines for digital pathology tiles, chest radiographs, and longitudinal EHR sequences.
