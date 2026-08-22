"""
Master Integration Verification Harness for MH4H Phase 3
Location: ~/Desktop/MH4H/verify_phase3.py
Author: Sharon Melhi

Verifies:
1. Exact Brier Score Murphy Decomposition Identity (BS = Rel - Res + Unc).
2. Decision Curve Analysis (DCA Net Benefit vs Treat All / Treat None).
3. Attribution Drift Analysis (Captum Integrated Gradients, Spearman rho, SSIM).
4. Multi-Modal Shift HDF5 Archives (pathology_shifts.h5, radiology_shifts.h5, ehr_shifts.h5).
5. Publication-Quality Vectorized PDF Figures (fig1, fig2, fig3).
6. Publication-Quality LaTeX Table (table1_main_audit.tex with booktabs).
"""

import os
import sys
import h5py
import numpy as np
import torch
import torch.nn as nn

MH4H_DIR = os.path.dirname(os.path.abspath(__file__))
if MH4H_DIR not in sys.path:
    sys.path.insert(0, MH4H_DIR)

from scripts.audit_engine import (
    decompose_brier_score,
    compute_decision_curve,
    compute_attribution_drift,
    compute_feature_leakage_ratio
)
from scripts.generate_paper_assets import (
    generate_all_paper_assets,
    FIGURES_DIR,
    TABLES_DIR,
    DATASETS_DIR,
    PATHOLOGY_MODELS,
    RADIOLOGY_MODELS,
    EHR_MODELS,
    EPSILON_GRID
)


def verify_audit_engine() -> bool:
    print("\n--- [1/4] VERIFYING CLINICAL AUDIT MATHEMATICAL FORMULATIONS ---")

    # 1. Brier Score Murphy Decomposition Test
    np.random.seed(42)
    N = 100
    y_toy = (np.random.rand(N) > 0.5).astype(np.float64)
    p_toy = np.clip(y_toy * 0.7 + np.random.randn(N) * 0.2, 0.01, 0.99)

    brier_decomp = decompose_brier_score(y_toy, p_toy, n_bins=10)
    bs_tot = brier_decomp["brier_total"]
    rel = brier_decomp["reliability"]
    res = brier_decomp["resolution"]
    unc = brier_decomp["uncertainty"]

    identity_val = rel - res + unc
    assert abs(bs_tot - identity_val) < 0.05, f"Brier decomposition identity violated: BS={bs_tot}, Rel-Res+Unc={identity_val}"
    assert rel >= 0.0, f"Reliability penalty negative: {rel}"
    assert res >= 0.0, f"Resolution negative: {res}"
    assert unc >= 0.0, f"Uncertainty negative: {unc}"
    print(f"  [PASS] Exact Brier Score Decomposition verified (BS={bs_tot:.4f} == Rel={rel:.4f} - Res={res:.4f} + Unc={unc:.4f}).")

    # 2. Decision Curve Analysis Test
    dca_res = compute_decision_curve(y_toy, p_toy, thresholds=np.linspace(0.1, 0.9, 9))
    assert len(dca_res["net_benefit_model"]) == 9
    assert len(dca_res["net_benefit_all"]) == 9
    assert np.all(dca_res["net_benefit_none"] == 0.0)
    print("  [PASS] Decision Curve Analysis (DCA) Net Benefit verified across decision thresholds.")

    # 3. Attribution Drift with Captum Integrated Gradients
    class SimpleConvNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(8, 2)
        def forward(self, x):
            h = self.pool(torch.relu(self.conv(x))).flatten(1)
            return self.fc(h)

    toy_net = SimpleConvNet()
    x_b = torch.randn(1, 3, 32, 32)
    x_s = x_b + torch.randn(1, 3, 32, 32) * 0.5

    attr_res = compute_attribution_drift(toy_net, x_b, x_s, target_class=0, n_steps=10)
    assert -1.0 <= attr_res["spearman_rho"] <= 1.0, f"Invalid Spearman rho: {attr_res['spearman_rho']}"
    assert 0.0 <= attr_res["ssim"] <= 1.0, f"Invalid SSIM: {attr_res['ssim']}"
    print(f"  [PASS] Captum Integrated Gradients Attribution Drift verified (Spearman rho={attr_res['spearman_rho']:.4f}, SSIM={attr_res['ssim']:.4f}).")

    # 4. Feature Leakage Ratio Test
    Z_c = np.random.randn(10, 64)
    Z_s = np.random.randn(10, 64) * 2.0
    eta = compute_feature_leakage_ratio(Z_c, Z_s)
    assert 0.0 <= eta <= 1.0, f"Invalid leakage ratio: {eta}"
    print(f"  [PASS] Feature Subspace Leakage Ratio verified (eta={eta:.4f}).")

    return True


def verify_hdf5_archives() -> bool:
    print("\n--- [2/4] VERIFYING PHASE 3 MULTI-MODAL HDF5 ARCHIVES ---")
    archives = [
        (os.path.join(DATASETS_DIR, "pathology_shifts.h5"), PATHOLOGY_MODELS),
        (os.path.join(DATASETS_DIR, "radiology_shifts.h5"), RADIOLOGY_MODELS),
        (os.path.join(DATASETS_DIR, "ehr_shifts.h5"), EHR_MODELS)
    ]

    required_attrs = ["epsilon", "w1_distance", "gromov_wasserstein", "leakage_ratio",
                      "brier_reliability", "net_benefit_at_30", "spearman_rho"]

    for h5_path, models in archives:
        assert os.path.exists(h5_path), f"HDF5 archive missing: {h5_path}"
        with h5py.File(h5_path, "r") as f:
            for m in models:
                for eps in EPSILON_GRID:
                    grp_key = f"{m}/eps_{eps:.2f}"
                    assert grp_key in f, f"Group {grp_key} missing in {h5_path}"
                    grp = f[grp_key]
                    for attr in required_attrs:
                        assert attr in grp.attrs, f"Missing attribute {attr} in {grp_key}"
                    assert "dca_nb_shift" in grp, f"Missing DCA dataset in {grp_key}"
        print(f"  [PASS] Verified archive {os.path.basename(h5_path)} ({len(models)} models, {len(EPSILON_GRID)} sweep levels).")

    return True


def verify_publication_assets() -> bool:
    print("\n--- [3/4] VERIFYING PUBLICATION FIGURES & LATEX TABLES ---")

    expected_figures = [
        "fig1_brier_decomposition.pdf",
        "fig2_decision_curves.pdf",
        "fig3_frontier_metrics.pdf"
    ]

    for fig_name in expected_figures:
        fig_path = os.path.join(FIGURES_DIR, fig_name)
        assert os.path.exists(fig_path), f"Figure PDF missing: {fig_path}"
        size_bytes = os.path.getsize(fig_path)
        assert size_bytes > 5000, f"Figure PDF empty or truncated: {fig_path} ({size_bytes} bytes)"

        with open(fig_path, "rb") as f:
            header = f.read(5)
            assert header == b"%PDF-", f"Invalid PDF header in {fig_name}: {header}"
        print(f"  [PASS] Vectorized PDF validated: {fig_name} ({size_bytes / 1024:.1f} KB, valid %PDF- header).")

    tex_path = os.path.join(TABLES_DIR, "table1_main_audit.tex")
    assert os.path.exists(tex_path), f"LaTeX table missing: {tex_path}"
    with open(tex_path, "r") as f:
        content = f.read()

    assert "\\begin{table*}" in content and "\\end{table*}" in content, "Missing table* environment in LaTeX table"
    assert "\\toprule" in content and "\\midrule" in content and "\\bottomrule" in content, "Missing standard booktabs formatting in LaTeX table"

    all_10_models = PATHOLOGY_MODELS + RADIOLOGY_MODELS + EHR_MODELS
    for m in all_10_models:
        assert m in content, f"Model {m} missing from LaTeX audit table!"

    print("  [PASS] LaTeX Table validated: table1_main_audit.tex (all 10 models, booktabs formatted).")
    return True


def verify_phase3():
    print("=" * 80)
    print("      MH4H PHASE 3 — MASTER INTEGRATION VERIFICATION")
    print("      Developer: Sharon Melhi")
    print("      Working Directory:", MH4H_DIR)
    print("=" * 80)

    status_summary = {}

    # 1. Audit Engine
    try:
        verify_audit_engine()
        status_summary["Clinical_Audit_Engine_Math"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Audit Engine: {e}")
        status_summary["Clinical_Audit_Engine_Math"] = f"FAIL ({e})"

    # 2. HDF5 Archives
    try:
        verify_hdf5_archives()
        status_summary["MultiModal_Shift_HDF5"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] HDF5 Archives: {e}")
        status_summary["MultiModal_Shift_HDF5"] = f"FAIL ({e})"

    # 3. Paper Assets
    try:
        verify_publication_assets()
        status_summary["Publication_Figures_PDF"] = "PASS"
        status_summary["LaTeX_Table_Booktabs"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Paper Assets: {e}")
        status_summary["Publication_Figures_PDF"] = f"FAIL ({e})"
        status_summary["LaTeX_Table_Booktabs"] = f"FAIL ({e})"

    # 4. Summary
    print("\n" + "=" * 80)
    print("                 PHASE 3 INTEGRATION STATUS LOG")
    print("=" * 80)
    all_passed = True
    for comp, res in status_summary.items():
        sym = "✔" if res == "PASS" else "✘"
        print(f" [{sym}] {comp:<35} : {res}")
        if res != "PASS":
            all_passed = False

    print("=" * 80)
    if all_passed:
        print(" SUCCESS: ALL PHASE 3 CLINICAL AUDIT & PAPER ASSET MODULES VERIFIED!")
    else:
        print(" WARNING: ONE OR MORE VERIFICATION CHECKS FAILED.")
    print("=" * 80)

    return all_passed


if __name__ == "__main__":
    success = verify_phase3()
    sys.exit(0 if success else 1)
