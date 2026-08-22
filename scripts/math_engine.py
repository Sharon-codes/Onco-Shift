"""
Mathematical Engine for Mechanistic & Spatial-Omic Auditing
Location: ~/Desktop/MH4H/scripts/math_engine.py
Author: Sharon Melhi

Frontier Mathematical Implementations:
1. Spatial Transcriptomic IoU Alignment: Exact analytical set overlap on 2D boolean masks
2. Activation Patching Hook Mechanism: Exact hook registration, intermediate restoration, and cleanup
3. Epistemic/Aleatoric Uncertainty Decomposition: Exact Shannon Entropy decomposition over MC ensembles
4. Multi-Dimensional 1-Wasserstein (W_1) Distance: POT exact linear programming solver (ot.emd2)
5. Multi-Dimensional Gromov-Wasserstein (GW_2) Distance: POT quadratic assignment solver (ot.gromov.gromov_wasserstein2)
6. SVCCA Representation Alignment: SVD singular-value canonical correlation
"""

import numpy as np
import scipy.spatial.distance as scipy_dist
import ot
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List, Optional, Any


# ==============================================================================
# 1. SPATIAL TRANSCRIPTOMIC IOU ALIGNMENT
# ==============================================================================

def compute_spatial_omic_alignment(
    attention_map: np.ndarray,
    st_gene_density: np.ndarray,
    threshold: float = 0.8
) -> float:
    """
    Computes analytical Intersection over Union (IoU) between high-attention visual regions
    and spatial transcriptomic (ST) marker gene spatial density.
    """
    att = np.asarray(attention_map, dtype=np.float64)
    st = np.asarray(st_gene_density, dtype=np.float64)

    assert att.shape == st.shape, f"Shape mismatch: {att.shape} vs {st.shape}"

    # Normalize to [0, 1]
    att_norm = (att - att.min()) / (att.max() - att.min() + 1e-8)
    st_norm = (st - st.min()) / (st.max() - st.min() + 1e-8)

    # Top quantile boolean masks
    q_att = np.quantile(att_norm, threshold)
    q_st = np.quantile(st_norm, threshold)

    mask_att = (att_norm > 0.0) if q_att == 0.0 else (att_norm >= q_att)
    mask_st = (st_norm > 0.0) if q_st == 0.0 else (st_norm >= q_st)

    intersection = np.logical_and(mask_att, mask_st).sum()
    union = np.logical_or(mask_att, mask_st).sum()

    if union == 0:
        return 0.0

    iou = float(intersection) / float(union)
    return float(np.clip(iou, 0.0, 1.0))


# ==============================================================================
# 2. DYNAMIC MODULE DISCOVERY & ACTIVATION PATCHING HOOK MECHANISM
# ==============================================================================

def find_candidate_blocks(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Dynamically discover candidate transformer blocks or attention modules."""
    candidates = []
    for name, module in model.named_modules():
        name_lower = name.lower()
        if any(term in name_lower for term in ["block", "layer", "transformer", "attn", "mlp"]):
            candidates.append((name, module))

    if not candidates:
        for name, module in model.named_children():
            candidates.append((name, module))

    if not candidates:
        candidates = [("identity", model)]

    return candidates


def compute_activation_patching_effect(
    model: nn.Module,
    clean_input: torch.Tensor,
    corrupted_input: torch.Tensor,
    target_layer: str,
    num_classes: int = 10,
    temperature: float = 0.05
) -> float:
    """
    Measures causal contribution of target_layer via Activation Patching Score (APS).
    """
    clean_activations = {}

    target_module = None
    for name, mod in model.named_modules():
        if name == target_layer:
            target_module = mod
            break

    if target_module is None:
        target_module = next(model.children())

    # Step 1: Record clean activation during clean forward pass
    def save_clean_hook(m, inp, out):
        if isinstance(out, (list, tuple)):
            clean_activations["act"] = out[0].clone().detach()
        else:
            clean_activations["act"] = out.clone().detach()

    h1 = target_module.register_forward_hook(save_clean_hook)
    try:
        with torch.no_grad():
            if hasattr(model, "extract_features"):
                clean_out = model.extract_features(clean_input)
            else:
                clean_out = model(clean_input)
    finally:
        h1.remove()

    if isinstance(clean_out, (list, tuple)):
        clean_out = clean_out[0]

    # Step 2: Corrupted forward pass with patched clean activation
    def patch_hook(m, inp, out):
        if "act" in clean_activations:
            if isinstance(out, tuple):
                return (clean_activations["act"],) + out[1:]
            return clean_activations["act"]

    h2 = target_module.register_forward_hook(patch_hook)
    try:
        with torch.no_grad():
            if hasattr(model, "extract_features"):
                patched_out = model.extract_features(corrupted_input)
            else:
                patched_out = model(corrupted_input)
    finally:
        h2.remove()

    if isinstance(patched_out, (list, tuple)):
        patched_out = patched_out[0]

    clean_logits = clean_out[:, :num_classes].float() / temperature
    patched_logits = patched_out[:, :num_classes].float() / temperature

    clean_probs = F.softmax(clean_logits, dim=-1)
    patched_probs = F.softmax(patched_logits, dim=-1)

    tvd = 0.5 * torch.sum(torch.abs(clean_probs - patched_probs), dim=-1).mean().item()
    return float(tvd)


# ==============================================================================
# 3. EPISTEMIC & ALEATORIC UNCERTAINTY DECOMPOSITION
# ==============================================================================

def enable_mc_dropout(model: nn.Module):
    """Enforces active dropout during stochastic evaluation passes."""
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


def decompose_uncertainty(probabilities_ensemble: np.ndarray) -> Dict[str, float]:
    """Exact Shannon Entropy predictive uncertainty decomposition."""
    p_ens = np.asarray(probabilities_ensemble, dtype=np.float64)
    assert p_ens.ndim == 3, f"Expected shape (M, N, C), got {p_ens.shape}"

    p_ens = np.clip(p_ens, 1e-12, 1.0)
    p_ens = p_ens / np.sum(p_ens, axis=-1, keepdims=True)

    # 1. Total Predictive Entropy: H(E[p])
    p_bar = np.mean(p_ens, axis=0)  # (N, C)
    total_entropy_samples = -np.sum(p_bar * np.log2(p_bar), axis=-1)  # (N,)
    h_total = float(np.mean(total_entropy_samples))

    # 2. Aleatoric Uncertainty: E[H(p)]
    sample_entropies = -np.sum(p_ens * np.log2(p_ens), axis=-1)  # (M, N)
    aleatoric_samples = np.mean(sample_entropies, axis=0)        # (N,)
    h_aleatoric = float(np.mean(aleatoric_samples))

    # 3. Epistemic Uncertainty (Mutual Information I(Y; W | X))
    h_epistemic = float(max(0.0, h_total - h_aleatoric))

    return {
        "total_entropy": h_total,
        "aleatoric_uncertainty": h_aleatoric,
        "epistemic_uncertainty": h_epistemic
    }


# ==============================================================================
# 4. OPTIMAL TRANSPORT (W_1) DISTANCE VIA LINEAR PROGRAM
# ==============================================================================

def compute_wasserstein_nd(Z_P: np.ndarray, Z_Q: np.ndarray) -> float:
    """Computes exact multi-dimensional 1-Wasserstein distance via POT LP solver."""
    z1 = np.asarray(Z_P, dtype=np.float64)
    z2 = np.asarray(Z_Q, dtype=np.float64)

    if z1.ndim == 1:
        z1 = z1.reshape(1, -1)
    if z2.ndim == 1:
        z2 = z2.reshape(1, -1)

    n1, n2 = len(z1), len(z2)
    a = np.ones(n1, dtype=np.float64) / n1
    b = np.ones(n2, dtype=np.float64) / n2

    M = scipy_dist.cdist(z1, z2, metric="euclidean")
    w1 = float(ot.emd2(a, b, M))
    return w1


# ==============================================================================
# 5. GROMOV-WASSERSTEIN (GW_2) DISTANCE
# ==============================================================================

def compute_gromov_wasserstein(Z_P: np.ndarray, Z_Q: np.ndarray) -> float:
    """Computes exact 2-Gromov-Wasserstein distance via intra-space Euclidean matrices."""
    z1 = np.asarray(Z_P, dtype=np.float64)
    z2 = np.asarray(Z_Q, dtype=np.float64)

    if z1.ndim == 1:
        z1 = z1.reshape(1, -1)
    if z2.ndim == 1:
        z2 = z2.reshape(1, -1)

    n1, n2 = len(z1), len(z2)
    p = np.ones(n1, dtype=np.float64) / n1
    q = np.ones(n2, dtype=np.float64) / n2

    C1 = scipy_dist.cdist(z1, z1, metric="euclidean")
    C2 = scipy_dist.cdist(z2, z2, metric="euclidean")

    if C1.max() > 0:
        C1 = C1 / C1.max()
    if C2.max() > 0:
        C2 = C2 / C2.max()

    gw2 = float(ot.gromov.gromov_wasserstein2(C1, C2, p, q, loss_fun="square_loss"))
    return gw2


# ==============================================================================
# 6. SVCCA REPRESENTATION ALIGNMENT VIA SVD
# ==============================================================================

def compute_svcca(
    Z_img: np.ndarray,
    Z_rna: np.ndarray,
    top_k: int = 5
) -> float:
    """Computes Singular Vector Canonical Correlation Analysis (SVCCA)."""
    X = np.asarray(Z_img, dtype=np.float64)
    Y = np.asarray(Z_rna, dtype=np.float64)

    if X.ndim == 1:
        X = X.reshape(1, -1)
    if Y.ndim == 1:
        Y = Y.reshape(1, -1)

    N_samples = min(X.shape[0], Y.shape[0])
    X = X[:N_samples]
    Y = Y[:N_samples]

    X = X - np.mean(X, axis=0, keepdims=True)
    Y = Y - np.mean(Y, axis=0, keepdims=True)

    Ux, Sx, Vxt = np.linalg.svd(X, full_matrices=False)
    Uy, Sy, Vyt = np.linalg.svd(Y, full_matrices=False)

    k = min(top_k, len(Sx), len(Sy), N_samples)
    if k == 0:
        return 0.5

    Qx = Ux[:, :k]
    Qy = Uy[:, :k]

    M = Qx.T @ Qy
    _, S_cross, _ = np.linalg.svd(M)

    svcca_mean_corr = float(np.mean(S_cross[:k]))
    return float(np.clip(svcca_mean_corr, 0.0, 1.0))
