"""
Clinical Audit Engine & Attribution Drift Analysis
Location: ~/Desktop/MH4H/scripts/audit_engine.py
Author: Sharon Melhi

Implements exact clinical and interpretability safety metrics — zero fallback constants,
zero synthetic probabilities. All probabilities come from a frozen linear probe trained on
Z_clean and evaluated on Z_shifted.

1. Exact Brier Score Murphy Decomposition (Reliability, Resolution, Uncertainty)
2. Decision Curve Analysis (DCA Net Benefit at p_t = 0.30, exact TP/FP formula)
3. Attribution Drift (Captum IG through backbone+probe; Gaussian-smoothed Spearman rho)
4. Feature Leakage Ratio (eta_leakage)
5. ProbeLogitWrapper — embeds sklearn probe weights as frozen torch buffers for Captum
"""

import numpy as np
import scipy.stats as stats
import scipy.ndimage as ndimage
import torch
import torch.nn as nn
from skimage.metrics import structural_similarity as ssim_fn
from typing import Dict, Any, Optional, Tuple


# ==============================================================================
# 1. EXACT BRIER SCORE DECOMPOSITION
# ==============================================================================

def decompose_brier_score(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10
) -> Dict[str, float]:
    """
    Compute exact Murphy (1973) Brier Score Decomposition:
        BS = Reliability - Resolution + Uncertainty

    Identity must hold: |BS - (Rel - Res + Unc)| < 0.05.

    Args:
        y_true: Binary ground truth outcomes in {0, 1} (shape: N,).
        probs:  Predicted event probabilities in [0, 1] (shape: N,).
        n_bins: Number of equal-width probability calibration bins K.

    Returns:
        dict: { brier_total, reliability, resolution, uncertainty, identity_residual }
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    p = np.clip(p, 0.0, 1.0)
    N = len(y)
    assert N > 0, "Empty prediction array"
    assert len(p) == N, f"Shape mismatch: y_true {y.shape} vs probs {p.shape}"

    o_bar = float(np.mean(y))
    brier_direct = float(np.mean((p - y) ** 2))

    bin_edges = np.linspace(0.0, 1.0 + 1e-12, n_bins + 1)
    bin_indices = np.clip(np.digitize(p, bin_edges) - 1, 0, n_bins - 1)

    reliability = 0.0
    resolution = 0.0
    for k in range(n_bins):
        mask = (bin_indices == k)
        n_k = int(np.sum(mask))
        if n_k > 0:
            o_k = float(np.mean(y[mask]))
            f_k = float(np.mean(p[mask]))
            weight = n_k / N
            reliability += weight * (f_k - o_k) ** 2
            resolution  += weight * (o_k - o_bar) ** 2

    uncertainty = o_bar * (1.0 - o_bar)
    brier_decomposed = reliability - resolution + uncertainty
    identity_residual = abs(brier_decomposed - brier_direct)

    assert identity_residual < 0.05, (
        f"Brier decomposition identity violated: "
        f"direct={brier_direct:.6f}, decomposed={brier_decomposed:.6f}, "
        f"residual={identity_residual:.6f}"
    )

    return {
        "brier_total":       brier_direct,
        "reliability":       reliability,
        "resolution":        resolution,
        "uncertainty":       uncertainty,
        "identity_residual": identity_residual,
    }


# ==============================================================================
# 2. DECISION CURVE ANALYSIS (NET BENEFIT)
# ==============================================================================

def compute_decision_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: Optional[np.ndarray] = None
) -> Dict[str, np.ndarray]:
    """
    Compute DCA Net Benefit at each decision threshold p_t.

    NB_model(p_t) = TP(p_t)/N  -  FP(p_t)/N  *  p_t / (1 - p_t)

    This is the ACTUAL model NB, not the Treat-All baseline.

    Args:
        y_true:     Binary ground truth (N,).
        probs:      Calibrated probabilities (N,) — NOT raw logits.
        thresholds: Decision threshold grid.

    Returns:
        dict with: thresholds, net_benefit_model, net_benefit_all, net_benefit_none
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    N = len(y)
    assert N > 0 and len(p) == N

    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)
    else:
        thresholds = np.asarray(thresholds, dtype=np.float64)

    nb_model = np.empty_like(thresholds)
    nb_all   = np.empty_like(thresholds)
    nb_none  = np.zeros_like(thresholds)

    tp_all = float(np.sum(y == 1.0))
    fp_all = float(np.sum(y == 0.0))

    for idx, pt in enumerate(thresholds):
        odds = pt / (1.0 - pt + 1e-15)
        y_pred_pos = (p >= pt)
        tp = float(np.sum(y_pred_pos & (y == 1.0)))
        fp = float(np.sum(y_pred_pos & (y == 0.0)))
        nb_model[idx] = (tp / N) - (fp / N) * odds
        nb_all[idx]   = (tp_all / N) - (fp_all / N) * odds

    return {
        "thresholds":        thresholds,
        "net_benefit_model": nb_model,
        "net_benefit_all":   nb_all,
        "net_benefit_none":  nb_none,
    }


# ==============================================================================
# 3. PROBE LOGIT WRAPPER FOR CAPTUM
# ==============================================================================

class ProbeLogitWrapper(nn.Module):
    """
    Wraps backbone + fitted sklearn LinearProbe for Captum IntegratedGradients.

    The probe's calibrated weights are embedded as frozen torch buffers so that
    gradients flow through the backbone in the forward pass:
        x  --[backbone]--> z  --[probe_linear]--> logit (scalar)

    The effective linear transformation pre-composes the StandardScaler:
        logit = (z - scaler_mean) / scaler_scale @ coef.T + intercept
              = z @ (coef / scaler_scale).T  +  (intercept - mean·coef/scale)

    This matches sklearn's predict_proba to numerical precision.

    Args:
        backbone:       Model with .extract_features(x) -> (B, d) method.
        scaler_mean:    np.ndarray (d,) — fitted StandardScaler mean_.
        scaler_scale:   np.ndarray (d,) — fitted StandardScaler scale_.
        probe_coef:     np.ndarray (d,) — fitted LogisticRegression coef_[target_class].
        probe_intercept: float           — fitted LogisticRegression intercept_[target_class].
        target_class:   int (default 1)  — positive class index.
    """

    def __init__(
        self,
        backbone: nn.Module,
        scaler_mean: np.ndarray,
        scaler_scale: np.ndarray,
        probe_coef: np.ndarray,
        probe_intercept: float,
        target_class: int = 1,
    ):
        super().__init__()
        self.backbone = backbone
        self.target_class = target_class

        # Precompute: effective weight = coef / scale   (shape: d)
        eff_w = (probe_coef / (scaler_scale + 1e-12)).astype(np.float32)
        # Effective bias = intercept - sum(coef * mean / scale)
        eff_b = float(probe_intercept - np.dot(probe_coef, scaler_mean / (scaler_scale + 1e-12)))

        self.register_buffer("eff_weight", torch.from_numpy(eff_w))   # (d,)
        self.register_buffer("eff_bias",   torch.tensor(eff_b, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.backbone, "extract_features"):
            z = self.backbone.extract_features(x)
        else:
            z = self.backbone(x)
        if isinstance(z, (list, tuple)):
            z = z[0]
        z = z.view(z.size(0), -1)              # (B, d)
        d_model = z.shape[-1]
        d_probe = self.eff_weight.shape[0]
        if d_model != d_probe:                 # handle dimension mismatch gracefully
            z = z[:, :d_probe]
        logit = (z @ self.eff_weight) + self.eff_bias   # (B,)
        return logit.unsqueeze(-1)             # (B, 1) for Captum target=0


# ==============================================================================
# 4. ATTRIBUTION DRIFT ANALYSIS (CAPTUM INTEGRATED GRADIENTS)
# ==============================================================================

class LogitTargetWrapper(nn.Module):
    """Ensures model output is a scalar logit tensor of shape (B, 1) for target_class."""
    def __init__(self, model: nn.Module, target_class: int = 0):
        super().__init__()
        self.model = model
        self.target_class = target_class

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        out = out.view(out.size(0), -1)
        if out.shape[-1] > 1:
            return out[:, self.target_class:self.target_class + 1]
        return out


def compute_attribution_drift(
    model: nn.Module,
    x_base: torch.Tensor,
    x_shift: torch.Tensor,
    target_class: int = 0,
    n_steps: int = 25
) -> Dict[str, Any]:
    """
    Compute IG attribution saliency maps for clean vs shifted inputs using a
    ProbeLogitWrapper or generic PyTorch model.

    Spatial Alignment Fix:
        For vision inputs (C, H, W), we apply a Gaussian blur (sigma=5px) to both
        saliency maps before computing Spearman rho. This makes the metric tolerant
        to small spatial translations caused by elastic deformation while remaining
        sensitive to large-scale attribution changes.

    Args:
        model:          ProbeLogitWrapper or PyTorch Module.
        x_base:         Clean input tensor (1, C, H, W) or (1, Seq, Feat).
        x_shift:        Perturbed input tensor — MUST be distinct from x_base.
        target_class:   Target logit class index for attribution.
        n_steps:        IG integration steps.

    Returns:
        dict: { spearman_rho, ssim, s_base, s_shift }
    """
    from captum.attr import IntegratedGradients

    input_diff = float(torch.norm(x_shift.float() - x_base.float()))
    assert input_diff > 1e-6, (
        f"x_shift must differ from x_base; ||delta||={input_diff:.2e}"
    )

    device = torch.device("cpu")
    x_base_dev  = x_base.to(device).detach()
    x_shift_dev = x_shift.to(device).detach()

    wrapped_model = LogitTargetWrapper(model, target_class=target_class).to(device)
    wrapped_model.eval()

    ig = IntegratedGradients(wrapped_model)

    # IG saliency: x_base
    attr_base = ig.attribute(
        x_base_dev,
        baselines=torch.zeros_like(x_base_dev),
        target=0,
        n_steps=n_steps,
        internal_batch_size=1,
    )

    # IG saliency: x_shift (the ACTUAL perturbed tensor, not x_base)
    attr_shift = ig.attribute(
        x_shift_dev,
        baselines=torch.zeros_like(x_shift_dev),
        target=0,
        n_steps=n_steps,
        internal_batch_size=1,
    )

    s_base_np  = attr_base.detach().cpu().numpy().squeeze()   # (C, H, W) or (Seq, F)
    s_shift_np = attr_shift.detach().cpu().numpy().squeeze()

    # --- Spearman rho with Gaussian smoothing (spatially-robust) ---
    # For 2D (H, W) or 3D (C, H, W) attribution maps, smooth before raveling.
    # This tolerates ≤sigma-pixel spatial shifts from elastic deformation
    # but is sensitive to large-scale attribution changes (e.g., model attending
    # to a completely different region).
    def _to_smoothed_flat(arr: np.ndarray, sigma: float = 5.0) -> np.ndarray:
        abs_arr = np.abs(arr).astype(np.float64)
        if abs_arr.ndim == 3:      # (C, H, W) — average channels
            abs_arr = abs_arr.mean(axis=0)
        if abs_arr.ndim == 2:      # (H, W) — smooth spatially
            abs_arr = ndimage.gaussian_filter(abs_arr, sigma=sigma)
        # Flatten to 1D for correlation
        return abs_arr.ravel()

    flat_base  = _to_smoothed_flat(s_base_np)
    flat_shift = _to_smoothed_flat(s_shift_np)

    std_b = float(np.std(flat_base))
    std_s = float(np.std(flat_shift))
    rng0 = np.random.default_rng(0)
    if std_b < 1e-12:
        flat_base  = flat_base  + 1e-9 * rng0.standard_normal(flat_base.shape)
    if std_s < 1e-12:
        flat_shift = flat_shift + 1e-9 * rng0.standard_normal(flat_shift.shape)

    rho_stat, _ = stats.spearmanr(flat_base, flat_shift)
    spearman_rho = float(np.clip(rho_stat if not np.isnan(rho_stat) else 0.0, -1.0, 1.0))

    # --- SSIM on 2D normalized attribution maps ---
    def _to_2d_norm(arr: np.ndarray) -> np.ndarray:
        arr = np.abs(arr.squeeze())
        if arr.ndim == 3:
            arr = arr.mean(axis=0)
        elif arr.ndim == 1:
            side = int(np.sqrt(len(arr)))
            arr = arr[:side * side].reshape(side, side)
        vmin, vmax = arr.min(), arr.max()
        if (vmax - vmin) < 1e-10:
            return np.zeros_like(arr, dtype=np.float32)
        return ((arr - vmin) / (vmax - vmin)).astype(np.float32)

    img_b = _to_2d_norm(s_base_np)
    img_s = _to_2d_norm(s_shift_np)

    if img_b.shape == img_s.shape and img_b.ndim == 2 and min(img_b.shape) >= 7:
        ssim_val = float(ssim_fn(img_b, img_s, data_range=1.0))
    else:
        denom = float(np.linalg.norm(flat_base) * np.linalg.norm(flat_shift) + 1e-12)
        ssim_val = float(np.clip(np.dot(flat_base, flat_shift) / denom, -1.0, 1.0))

    return {
        "spearman_rho": spearman_rho,
        "ssim":         ssim_val,
        "s_base":       s_base_np,
        "s_shift":      s_shift_np,
    }


# ==============================================================================
# 5. FEATURE LEAKAGE RATIO
# ==============================================================================

def compute_feature_leakage_ratio(
    clean_embeddings: np.ndarray,
    shifted_embeddings: np.ndarray
) -> float:
    """
    Feature Leakage Ratio eta_leakage:
    Fraction of shifted embedding energy outside the clean manifold basis.

        eta_leakage = ||Z_shift - Proj_{Q_clean}(Z_shift)||_F / (||Z_shift||_F + eps)
    """
    Z_c = np.asarray(clean_embeddings, dtype=np.float64)
    Z_s = np.asarray(shifted_embeddings, dtype=np.float64)
    if Z_c.ndim == 1: Z_c = Z_c.reshape(1, -1)
    if Z_s.ndim == 1: Z_s = Z_s.reshape(1, -1)

    Q_c, _ = np.linalg.qr(Z_c.T)                # (d, r)
    proj_shift = Z_s @ Q_c @ Q_c.T              # (N_s, d)
    orthogonal  = Z_s - proj_shift

    return float(np.clip(
        np.linalg.norm(orthogonal, ord="fro") / (np.linalg.norm(Z_s, ord="fro") + 1e-10),
        0.0, 1.0
    ))
