"""
TTA & Temperature Scaling Mitigation Engine for Project MH4H
Location: ~/Desktop/MH4H/scripts/mitigation_engine.py
Author: Sharon Melhi

Implements:
1. Test-Time Augmentation (TTA) for image and EHR modalities.
2. Post-hoc Temperature Scaling to calibrate probabilities under distribution shift.
3. Comparative audit metrics (Brier score reliability, net benefit at pt=0.30, conformal gap) before/after TTA.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.optimize as opt
from typing import Dict, Any, List, Tuple
from scripts.audit_engine import decompose_brier_score, compute_decision_curve


# ==============================================================================
# 1. TEST-TIME AUGMENTATION (TTA) PIPELINE
# ==============================================================================

def generate_tta_variations(
    x_single: torch.Tensor,
    modality_type: str,
    K: int = 5,
    seed: int = 42
) -> torch.Tensor:
    """
    Generate K stochastic variations of a single sample (image or EHR sequence) for TTA.
    
    Args:
        x_single: Tensor of shape (C, H, W) or (Seq, Feat).
        modality_type: "Pathology", "Radiology", or "EHR".
        K: Number of augmentations.
        seed: Random seed.
        
    Returns:
        Tensor of shape (K, *input_shape).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    variations = [x_single.clone()]
    
    for k in range(1, K):
        if modality_type in ["Pathology", "Radiology"]:
            # Image variations: rotation, spatial jitter, and pixel intensity noise
            augmented = x_single.clone()
            
            # 1. Subtle 90-degree rotations (k % 4)
            if k % 2 == 1:
                augmented = torch.rot90(augmented, k % 4, dims=[1, 2])
            
            # 2. Add subtle Gaussian noise to simulate sensor/stain variations
            noise = torch.randn_like(augmented) * 0.015
            augmented = torch.clamp(augmented + noise, 0.0, 1.0)
            
            variations.append(augmented)
        else:
            # EHR variations: minor sequence feature jitter and feature dropout
            augmented = x_single.clone()
            
            # 1. Add feature level noise
            noise = torch.randn_like(augmented) * 0.01
            
            # 2. Random token/feature dropout (5% missingness injection)
            dropout_mask = (torch.rand_like(augmented) > 0.05).float()
            
            augmented = (augmented + noise) * dropout_mask
            variations.append(augmented)
            
    return torch.stack(variations, dim=0)


def evaluate_tta_sample(
    backbone: nn.Module,
    probe_wrapper: nn.Module,
    x_single: torch.Tensor,
    modality_type: str,
    K: int = 5
) -> float:
    """
    Evaluate a single sample with TTA: average predicted probabilities across K augmentations.
    
    Args:
        backbone: Model backbone with extract_features() method.
        probe_wrapper: Fitted ProbeLogitWrapper.
        x_single: Tensor of shape (C, H, W) or (Seq, Feat).
        modality_type: Modality type.
        K: TTA variations.
        
    Returns:
        Average probability (float).
    """
    # Generate variations
    tta_batch = generate_tta_variations(x_single, modality_type, K=K)  # (K, C, H, W) or (K, Seq, Feat)
    
    # Run through backbone & probe
    with torch.no_grad():
        logits = probe_wrapper(tta_batch)  # (K, 1)
        probs = torch.sigmoid(logits).cpu().numpy().ravel()
        
    return float(np.mean(probs))


# ==============================================================================
# 2. POST-HOC LOGIT TEMPERATURE SCALING
# ==============================================================================

def fit_temperature_scaling(
    logits: np.ndarray,
    y_true: np.ndarray
) -> float:
    """
    Fit a temperature T > 0 on validation logits using 1D optimization to minimize NLL.
    """
    def cross_entropy_loss(t: float) -> float:
        t = max(t, 0.01)
        scaled_logits = logits / t
        p = 1.0 / (1.0 + np.exp(-scaled_logits))
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
        nll = -np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
        return float(nll)

    res = opt.minimize_scalar(cross_entropy_loss, bounds=(0.05, 5.0), method="bounded")
    return float(res.x)


# ==============================================================================
# 3. COMPARATIVE AUDIT EVALUATOR
# ==============================================================================

def audit_mitigated_performance(
    y_true: np.ndarray,
    probs_mitigated: np.ndarray
) -> Dict[str, float]:
    """
    Compute Brier score reliability, net benefit at 0.30, and coverage gap for mitigated probabilities.
    """
    brier_dict = decompose_brier_score(y_true, probs_mitigated)
    dca = compute_decision_curve(y_true, probs_mitigated)
    
    pt30_idx = int(np.argmin(np.abs(dca["thresholds"] - 0.30)))
    nb_at_30 = float(dca["net_benefit_model"][pt30_idx])
    
    coverage_gap = float(np.abs(np.mean(probs_mitigated >= 0.5) - float(np.mean(y_true))))
    
    return {
        "brier_total": float(brier_dict["brier_total"]),
        "brier_reliability": float(brier_dict["reliability"]),
        "brier_resolution": float(brier_dict["resolution"]),
        "brier_uncertainty": float(brier_dict["uncertainty"]),
        "net_benefit_at_30": nb_at_30,
        "conformal_coverage_gap": coverage_gap
    }
