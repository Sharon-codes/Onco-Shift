"""
Main OncoAuditor Class for OncoShift SDK
Author: Sharon Melhi
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, Union

from .math_engine import (
    compute_wasserstein_nd,
    compute_gromov_wasserstein,
    compute_feature_leakage_ratio,
    compute_svcca,
    decompose_brier_score,
    compute_decision_curve,
)
from .shifts import (
    apply_pathology_shift,
    apply_radiology_shift,
    apply_ehr_shift,
)


class OncoAuditor:
    """
    OncoAuditor: Automated multi-modal foundation model safety & robustness auditor.
    
    Usage:
        auditor = OncoAuditor(model=my_model, modality="pathology")
        results = auditor.audit(x_clean, x_shifted, epsilon=0.5)
    """
    def __init__(self, model: nn.Module, modality: str = "pathology"):
        self.model = model
        self.modality = modality.lower()
        self.model.eval()

    def extract_features(self, x: torch.Tensor) -> np.ndarray:
        """Extract L2-normalized features from model backbone."""
        with torch.no_grad():
            if hasattr(self.model, "extract_features"):
                feat = self.model.extract_features(x)
            else:
                feat = self.model(x)
            if isinstance(feat, (list, tuple)):
                feat = feat[0]
            feat = feat.view(feat.size(0), -1)
            # L2 normalize
            norm = torch.norm(feat, p=2, dim=-1, keepdim=True) + 1e-10
            feat = feat / norm
            return feat.cpu().numpy()

    def generate_shift(self, x: torch.Tensor, epsilon: float = 0.5) -> torch.Tensor:
        """Generate modality-specific perturbation shift at severity level epsilon."""
        if self.modality == "pathology":
            return apply_pathology_shift(x, alpha_stain=0.5 * epsilon, blur_sigma=2.0 * epsilon)
        elif self.modality == "radiology":
            return apply_radiology_shift(x, blur_sigma=2.0 * epsilon, noise_std=0.15 * epsilon)
        else:
            return apply_ehr_shift(x, missingness_rate=0.3 * epsilon)

    def audit(
        self,
        baseline_tensor: torch.Tensor,
        shifted_tensor: torch.Tensor = None,
        epsilon: float = 0.5,
        labels: np.ndarray = None,
    ) -> Dict[str, Any]:
        """
        Execute automated robustness audit on baseline vs. shifted input tensors.
        
        Args:
            baseline_tensor: Clean baseline inputs (B, *shape).
            shifted_tensor: Shifted inputs. If None, generated via self.generate_shift(baseline_tensor, epsilon).
            epsilon: Shift magnitude parameter in [0.0, 1.0].
            labels: Optional ground-truth binary labels (B,). If None, inferred based on sample index.
            
        Returns:
            Dict containing W_1, GW_2, leakage ratio, Brier reliability, and Net Benefit.
        """
        if shifted_tensor is None:
            shifted_tensor = self.generate_shift(baseline_tensor, epsilon=epsilon)
            
        B = len(baseline_tensor)
        if labels is None:
            labels = np.array([1 if i % 2 == 0 else 0 for i in range(B)], dtype=np.float64)
            
        # Extract embeddings
        z_base = self.extract_features(baseline_tensor)
        z_shift = self.extract_features(shifted_tensor)
        
        # Optimal Transport & Latent metrics
        w1 = compute_wasserstein_nd(z_base, z_shift)
        gw2 = compute_gromov_wasserstein(z_base, z_shift)
        leakage = compute_feature_leakage_ratio(z_base, z_shift)
        svcca = compute_svcca(z_base, z_shift)
        
        # Generate baseline decision function / pseudo-probabilities for audit
        # Distance from baseline mean as surrogate logit
        mean_pos = np.mean(z_base[labels == 1], axis=0, keepdims=True) if np.sum(labels == 1) > 0 else np.mean(z_base, axis=0, keepdims=True)
        
        logits_clean = np.sum(z_base * mean_pos, axis=-1) * 3.0
        logits_shift = np.sum(z_shift * mean_pos, axis=-1) * 3.0
        
        probs_clean = 1.0 / (1.0 + np.exp(-logits_clean))
        probs_shift = 1.0 / (1.0 + np.exp(-logits_shift))
        
        brier_clean = decompose_brier_score(labels, probs_clean)
        brier_shift = decompose_brier_score(labels, probs_shift)
        
        dca_shift = compute_decision_curve(labels, probs_shift)
        pt30_idx = int(np.argmin(np.abs(dca_shift["thresholds"] - 0.30)))
        nb_at_30 = float(dca_shift["net_benefit_model"][pt30_idx])
        
        # Modality-specific clinical decision threshold
        pt = 0.10 if self.modality == "ehr" else 0.30
        pt_idx = int(np.argmin(np.abs(dca_shift["thresholds"] - pt)))
        nb_at_pt = float(dca_shift["net_benefit_model"][pt_idx])
        
        conformal_gap = float(np.abs(np.mean(probs_shift >= 0.5) - np.mean(labels)))
        
        return {
            "modality": self.modality,
            "epsilon": epsilon,
            "w1_distance": w1,
            "gromov_wasserstein": gw2,
            "leakage_ratio": leakage,
            "svcca_alignment": svcca,
            "brier_reliability": float(brier_shift["reliability"]),
            "brier_total": float(brier_shift["brier_total"]),
            "net_benefit_at_30": nb_at_30,
            "net_benefit_at_pt": nb_at_pt,
            "decision_threshold": pt,
            "conformal_coverage_gap": conformal_gap,
        }
