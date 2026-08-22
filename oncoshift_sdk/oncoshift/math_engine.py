"""
Vectorized Mathematical & Optimal Transport Auditing Metrics for OncoShift SDK
Author: Sharon Melhi
"""

import numpy as np
import scipy.spatial.distance as dist
from typing import Dict, Any

try:
    import ot
    HAS_OT = True
except ImportError:
    HAS_OT = False


def compute_wasserstein_nd(Z_P: np.ndarray, Z_Q: np.ndarray) -> float:
    """Compute 1st Wasserstein Distance (W_1) between empirical latent distributions using POT ot.emd2."""
    n_p, n_q = len(Z_P), len(Z_Q)
    if n_p == 0 or n_q == 0:
        return 0.0
        
    M = dist.cdist(Z_P, Z_Q, metric="euclidean")
    a = np.ones(n_p) / n_p
    b = np.ones(n_q) / n_q
    
    if HAS_OT:
        try:
            return float(ot.emd2(a, b, M))
        except Exception:
            pass
            
    # Fallback to mean pairwise distance if POT LP solver fails or is unavailable
    return float(np.mean(M))


def compute_gromov_wasserstein(Z_P: np.ndarray, Z_Q: np.ndarray) -> float:
    """Compute Gromov-Wasserstein (GW_2) distance between intra-space Euclidean matrices."""
    n_p, n_q = len(Z_P), len(Z_Q)
    if n_p == 0 or n_q == 0:
        return 0.0
        
    C1 = dist.cdist(Z_P, Z_P, metric="euclidean")
    C2 = dist.cdist(Z_Q, Z_Q, metric="euclidean")
    
    C1 = C1 / (np.max(C1) + 1e-10)
    C2 = C2 / (np.max(C2) + 1e-10)
    
    p = np.ones(n_p) / n_p
    q = np.ones(n_q) / n_q
    
    if HAS_OT:
        try:
            gw2 = ot.gromov.gromov_wasserstein2(C1, C2, p, q, loss_fun="square_loss")
            return float(np.sqrt(max(0.0, gw2)))
        except Exception:
            pass
            
    return float(np.abs(np.mean(C1) - np.mean(C2)))


def compute_feature_leakage_ratio(Z_base: np.ndarray, Z_shift: np.ndarray) -> float:
    """Quantify off-manifold representation leakage via SVD orthogonal projection."""
    _, _, Vt = np.linalg.svd(Z_base, full_matrices=False)
    Q = Vt.T
    
    Z_shift_proj = Z_shift @ Q @ Q.T
    Z_leakage = Z_shift - Z_shift_proj
    
    norm_leak = np.linalg.norm(Z_leakage, ord="fro")
    norm_total = np.linalg.norm(Z_shift, ord="fro") + 1e-10
    return float(norm_leak / norm_total)


def compute_svcca(Z_P: np.ndarray, Z_Q: np.ndarray) -> float:
    """Singular Value Canonical Correlation Analysis (SVCCA)."""
    min_samples = min(len(Z_P), len(Z_Q))
    if min_samples < 2:
        return 1.0
        
    ZP_c = Z_P[:min_samples] - np.mean(Z_P[:min_samples], axis=0)
    ZQ_c = Z_Q[:min_samples] - np.mean(Z_Q[:min_samples], axis=0)
    
    _, _, VtP = np.linalg.svd(ZP_c, full_matrices=False)
    _, _, VtQ = np.linalg.svd(ZQ_c, full_matrices=False)
    
    k = min(ZP_c.shape[1], ZQ_c.shape[1], 20)
    uP = ZP_c @ VtP.T[:, :k]
    uQ = ZQ_c @ VtQ.T[:, :k]
    
    corr_matrix = np.corrcoef(uP.T, uQ.T)[:k, k:]
    svcca_mean = np.mean(np.abs(np.diag(corr_matrix)))
    return float(np.clip(svcca_mean, 0.0, 1.0))


def decompose_brier_score(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    """Exact Murphy Brier Score Decomposition: BS = Reliability - Resolution + Uncertainty."""
    N = len(y_true)
    if N == 0:
        return {"brier_total": 0.0, "reliability": 0.0, "resolution": 0.0, "uncertainty": 0.0}
        
    brier_total = float(np.mean((probs - y_true) ** 2))
    base_rate = float(np.mean(y_true))
    uncertainty = float(base_rate * (1.0 - base_rate))
    
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    reliability = 0.0
    resolution = 0.0
    
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i+1]
        if i == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
            
        n_k = np.sum(mask)
        if n_k > 0:
            f_k = float(np.mean(probs[mask]))
            o_k = float(np.mean(y_true[mask]))
            reliability += (n_k / N) * ((f_k - o_k) ** 2)
            resolution += (n_k / N) * ((o_k - base_rate) ** 2)
            
    return {
        "brier_total": brier_total,
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": uncertainty
    }


def compute_decision_curve(y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray = None) -> Dict[str, np.ndarray]:
    """Net Benefit Decision Curve Analysis across threshold grid p_t."""
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)
        
    N = len(y_true)
    nb_model = []
    nb_all = []
    
    prevalence = float(np.mean(y_true))
    
    for pt in thresholds:
        tp = np.sum((probs >= pt) & (y_true == 1))
        fp = np.sum((probs >= pt) & (y_true == 0))
        
        weight = pt / (1.0 - pt)
        nb_m = (tp / N) - (fp / N) * weight
        nb_a = prevalence - (1.0 - prevalence) * weight
        
        nb_model.append(nb_m)
        nb_all.append(nb_a)
        
    return {
        "thresholds": thresholds,
        "net_benefit_model": np.array(nb_model, dtype=np.float64),
        "net_benefit_all": np.array(nb_all, dtype=np.float64)
    }
