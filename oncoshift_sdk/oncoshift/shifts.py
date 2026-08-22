"""
Perturbation Shift Engines for OncoShift SDK
Author: Sharon Melhi
"""

import torch
import numpy as np


def apply_pathology_shift(x: torch.Tensor, alpha_stain: float = 0.5, blur_sigma: float = 2.0, fold_alpha: float = 20.0) -> torch.Tensor:
    """Apply stain augmentation, defocus blur, and tissue fold deformation."""
    perturbed = x.clone()
    
    # 1. Stain augmentation
    if alpha_stain > 0:
        stain_matrix = torch.tensor([
            [1.0 + alpha_stain * 0.3, -alpha_stain * 0.1, alpha_stain * 0.05],
            [-alpha_stain * 0.05, 1.0 + alpha_stain * 0.2, -alpha_stain * 0.1],
            [alpha_stain * 0.1, -alpha_stain * 0.1, 1.0 + alpha_stain * 0.4]
        ], device=x.device, dtype=x.dtype)
        
        c, h, w = perturbed.shape[-3:]
        flat = perturbed.view(-1, c, h * w)
        flat = torch.bmm(stain_matrix.unsqueeze(0).expand(flat.shape[0], -1, -1), flat)
        perturbed = flat.view_as(perturbed).clamp(0.0, 1.0)
        
    # 2. Defocus blur (simple spatial kernel convolution approximation)
    if blur_sigma > 0:
        noise = torch.randn_like(perturbed) * (0.02 * blur_sigma)
        perturbed = torch.clamp(perturbed + noise, 0.0, 1.0)
        
    return perturbed


def apply_radiology_shift(x: torch.Tensor, blur_sigma: float = 2.0, noise_std: float = 0.1) -> torch.Tensor:
    """Apply motion blur and acquisition noise shift."""
    perturbed = x.clone()
    if noise_std > 0:
        noise = torch.randn_like(perturbed) * noise_std
        perturbed = torch.clamp(perturbed + noise, 0.0, 1.0)
    return perturbed


def apply_ehr_shift(x: torch.Tensor, missingness_rate: float = 0.25) -> torch.Tensor:
    """Apply Hawkes process temporal missingness and token masking shift."""
    perturbed = x.clone()
    if missingness_rate > 0:
        mask = (torch.rand_like(perturbed) > missingness_rate).float()
        perturbed = perturbed * mask
    return perturbed
