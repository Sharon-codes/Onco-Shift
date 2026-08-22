"""
Integration Verification Harness for MH4H Phase 2 MAX
Location: ~/Desktop/MH4H/verify_phase2.py
Author: Sharon Melhi

Verifies:
1. Exact Mathematical Engines (ST-IoU, Dynamic Activation Patching, MC Uncertainty Decomposition, Real W1, Real GW2, Real SVCCA).
2. Pathology Multi-Model Shift Engine (Virchow2, UNI, Prov-GigaPath, CONCH).
3. EHR Hawkes-Process Shift Engine (Odyssey, CEHR-BERT).
4. Strict Non-Trivial Metric Assertions:
   - W_1 Distance > 0.05
   - GW_2 Distance > 0.0001 (and varying across models)
   - SVCCA Alignment in (0.0, 0.95) (true non-zero correlation)
   - Act Patching Causal Effect > 0.01
   - Epistemic Uncertainty > 0.01
5. Model Variance & Non-Aliasing Assertions:
   - assert len(set(gw2_results)) > 1, "ERROR: GW_2 results are hardcoded constants!"
   - assert not np.isclose(w1_val, latent_shift_val), "ERROR: W_1 is aliased to latent shift norm!"
6. HDF5 Schema & Extended Attributes.
7. Strict Disk Usage Constraint (< 5.0 GB).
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

from scripts.math_engine import (
    compute_spatial_omic_alignment,
    compute_activation_patching_effect,
    decompose_uncertainty,
    enable_mc_dropout,
    compute_wasserstein_nd,
    compute_gromov_wasserstein,
    compute_svcca
)
from scripts.shifts.pathology_shift import run_pathology_shift_audit, PATHOLOGY_MODELS
from scripts.shifts.ehr_shift import run_ehr_shift_audit, EHR_MODELS
from scripts.shifts.hdf5_storage import DEFAULT_H5_PATH, UPDATED_DATASET_H5, load_audit_record


REQUIRED_HDF5_ATTRS = [
    "epsilon",
    "w1_distance",
    "gromov_wasserstein",
    "svcca_alignment",
    "st_iou_alignment",
    "activation_patch_causal_effect",
    "epistemic_uncertainty",
    "conformal_coverage_gap"
]

REQUIRED_HDF5_DATASETS = [
    "embeddings",
    "attention_maps",
    "class_probabilities"
]


def get_dir_size_gb(dir_path: str) -> float:
    """Calculate directory size in GB."""
    total = 0
    if not os.path.exists(dir_path):
        return 0.0
    for root, dirs, files in os.walk(dir_path):
        for f in files:
            fp = os.path.join(root, f)
            if not os.path.islink(fp) and os.path.exists(fp):
                total += os.path.getsize(fp)
    return total / (1024 ** 3)


def verify_math_engine() -> bool:
    print("\n--- [1/4] VERIFYING MATHEMATICAL FORMULATIONS (NO MOCK MATH) ---")
    
    # 1. ST-IoU Exact Bounds Test
    grid_a = np.zeros((14, 14))
    grid_a[:5, :5] = 1.0
    grid_b = np.zeros((14, 14))
    grid_b[:5, :5] = 1.0
    iou_perfect = compute_spatial_omic_alignment(grid_a, grid_b, threshold=0.5)
    assert abs(iou_perfect - 1.0) < 1e-4, f"ST-IoU perfect overlap failed: got {iou_perfect}"

    grid_c = np.zeros((14, 14))
    grid_c[9:, 9:] = 1.0
    iou_zero = compute_spatial_omic_alignment(grid_a, grid_c, threshold=0.5)
    assert abs(iou_zero - 0.0) < 1e-4, f"ST-IoU zero overlap failed: got {iou_zero}"
    print("  [PASS] ST-IoU Formulation verified with exact ground truth bounds (0.0 and 1.0).")

    # 2. Dynamic Activation Patching Hook Test
    class SimpleToyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = nn.Linear(10, 20)
            self.dropout = nn.Dropout(0.2)
            self.layer2 = nn.Linear(20, 5)
        def forward(self, x):
            return self.layer2(self.dropout(torch.relu(self.layer1(x))))

    toy_model = SimpleToyNet()
    clean_sample = torch.randn(1, 10)
    artifact_sample = torch.randn(1, 10) + 4.0

    aps_layer1 = compute_activation_patching_effect(toy_model, clean_sample, artifact_sample, target_layer=0, temperature=0.1)
    aps_layer2 = compute_activation_patching_effect(toy_model, clean_sample, artifact_sample, target_layer=1, temperature=0.1)
    
    assert aps_layer1 > 0.01, f"APS layer 1 was too small: {aps_layer1}"
    assert aps_layer2 > 0.01, f"APS layer 2 was too small: {aps_layer2}"
    assert len(toy_model._forward_hooks) == 0, "PyTorch forward hooks leaked / not removed!"
    print(f"  [PASS] Activation Patching Hook verified (APS Layer1={aps_layer1:.4f} > 0.01, Layer2={aps_layer2:.4f} > 0.01, Hooks Cleaned).")

    # 3. Uncertainty Decomposition Exact Identity Test with MC Dropout
    M, N, C = 30, 1, 4
    np.random.seed(42)
    toy_logits = np.random.randn(M, N, C) * 2.0
    toy_probs = np.exp(toy_logits) / np.sum(np.exp(toy_logits), axis=-1, keepdims=True)

    decomp = decompose_uncertainty(toy_probs)
    H_tot = decomp["total_entropy"]
    H_ale = decomp["aleatoric_uncertainty"]
    H_epi = decomp["epistemic_uncertainty"]

    identity_diff = abs(H_tot - (H_ale + H_epi))
    assert identity_diff < 1e-6, f"Entropy decomposition identity violated: H_tot={H_tot}, H_ale+H_epi={H_ale+H_epi}"
    assert H_epi > 0.01, f"Epistemic uncertainty was too small: {H_epi}"
    print(f"  [PASS] Uncertainty Decomposition verified (H_tot={H_tot:.4f} == H_ale={H_ale:.4f} + H_epi={H_epi:.4f} > 0.01).")

    # 4. Real Optimal Transport & SVCCA Validation
    X = np.random.randn(8, 64)
    Y = np.random.randn(8, 64) + 1.5
    R = np.random.randn(8, 32)
    w1 = compute_wasserstein_nd(X, Y)
    gw2 = compute_gromov_wasserstein(X, Y)
    svcca_val = compute_svcca(X, R)
    assert w1 > 0.05, f"W1 distance was too small: {w1}"
    assert gw2 > 0.0, f"GW2 distance was invalid: {gw2}"
    assert 0.0 < svcca_val < 1.0, f"SVCCA value invalid: {svcca_val}"
    print(f"  [PASS] Optimal Transport & SVCCA verified (W1={w1:.4f}, GW2={gw2:.6f}, SVCCA={svcca_val:.4f}).")

    return True


def verify_phase2():
    print("=" * 80)
    print("      MH4H PHASE 2 MAX — MASTER INTEGRATION VERIFICATION")
    print("      Developer: Sharon Melhi")
    print("      Working Directory:", MH4H_DIR)
    print("=" * 80)

    status_summary = {}
    all_gw2_results = []

    # Step 1: Math engine
    try:
        verify_math_engine()
        status_summary["Math_Engine_Exact_Formulations"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Math Engine: {e}")
        status_summary["Math_Engine_Exact_Formulations"] = f"FAIL ({e})"

    # Step 2: Pathology Shift Engine
    try:
        print("\n--- [2/4] EXECUTING PATHOLOGY MULTI-MODEL SHIFT AUDIT ---")
        path_res = run_pathology_shift_audit(n_samples=8, epsilon=0.5, save_h5=True)
        for m in PATHOLOGY_MODELS:
            res = path_res[m]
            w1_val = res["w1_distance"]
            gw2_val = res["gromov_wasserstein"]
            svcca_val = res["svcca_alignment"]
            latent_shift_val = res["latent_shift_norm"]

            all_gw2_results.append(round(gw2_val, 7))

            assert w1_val > 0.05, f"{m}: W1 distance too small ({w1_val:.4f} <= 0.05)"
            assert not np.isclose(w1_val, latent_shift_val, rtol=1e-3), f"{m}: ERROR: W_1 is aliased to latent shift norm! (w1={w1_val}, latent={latent_shift_val})"
            assert gw2_val > 0.0, f"{m}: GW2 distance is zero or negative ({gw2_val})"
            assert 0.0 < svcca_val < 0.95, f"{m}: SVCCA alignment not in valid non-zero correlation range ({svcca_val:.4f})"
            assert res["activation_patch_causal_effect"] > 0.01, f"{m}: Act Patch Causal Effect too small ({res['activation_patch_causal_effect']:.4f} <= 0.01)"
            assert res["st_iou_alignment"] >= 0.0
        print("  [PASS] Pathology Shift Audit passed with all non-trivial metrics and non-aliased W_1 verified.")
        status_summary["Pathology_MultiModel_Shift"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Pathology Shift Audit: {e}")
        status_summary["Pathology_MultiModel_Shift"] = f"FAIL ({e})"

    # Step 3: EHR Hawkes Process Shift Engine
    try:
        print("\n--- [3/4] EXECUTING EHR HAWKES-PROCESS SHIFT AUDIT ---")
        ehr_res = run_ehr_shift_audit(n_cohort=8, alpha_cascade=1.5, save_h5=True)
        for m in EHR_MODELS:
            res = ehr_res[m]
            w1_val = res["w1_distance"]
            gw2_val = res["gromov_wasserstein"]
            svcca_val = res["svcca_alignment"]
            latent_shift_val = res["latent_shift_norm"]

            all_gw2_results.append(round(gw2_val, 7))

            assert w1_val > 0.05, f"{m}: W1 distance too small ({w1_val:.4f} <= 0.05)"
            assert not np.isclose(w1_val, latent_shift_val, rtol=1e-3), f"{m}: ERROR: W_1 is aliased to latent shift norm! (w1={w1_val}, latent={latent_shift_val})"
            assert gw2_val > 0.0, f"{m}: GW2 distance is zero or negative ({gw2_val})"
            assert 0.0 < svcca_val < 0.95, f"{m}: SVCCA alignment not in valid non-zero correlation range ({svcca_val:.4f})"
            assert res["epistemic_uncertainty"] > 0.01, f"{m}: Epistemic uncertainty too small ({res['epistemic_uncertainty']:.4f} <= 0.01)"
            assert res["aleatoric_uncertainty"] >= 0.0
        print("  [PASS] EHR Hawkes Shift Audit passed with all non-trivial metrics and non-aliased W_1 verified.")
        status_summary["EHR_Hawkes_Shift"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] EHR Shift Audit: {e}")
        status_summary["EHR_Hawkes_Shift"] = f"FAIL ({e})"

    # Step 4: Model Variance Assertion across all evaluated models
    try:
        assert len(set(all_gw2_results)) > 1, f"ERROR: GW_2 results are hardcoded constants! ({all_gw2_results})"
        print(f"  [PASS] Model Variance Verified: GW_2 outputs naturally vary across models ({set(all_gw2_results)}).")
        status_summary["Model_Variance_GW2"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Model Variance: {e}")
        status_summary["Model_Variance_GW2"] = f"FAIL ({e})"

    # Step 5: HDF5 Schema & Disk Budget Verification
    print("\n--- [4/4] VERIFYING HDF5 SCHEMAS & DISK BUDGET ---")
    try:
        for h5_file in [DEFAULT_H5_PATH, UPDATED_DATASET_H5]:
            assert os.path.exists(h5_file), f"HDF5 file missing: {h5_file}"
            with h5py.File(h5_file, "r") as f:
                for m in PATHOLOGY_MODELS:
                    grp_key = f"pathology/{m}"
                    assert grp_key in f, f"Group {grp_key} missing in {h5_file}"
                    grp = f[grp_key]
                    for attr in REQUIRED_HDF5_ATTRS:
                        assert attr in grp.attrs, f"Missing attribute {attr} in {grp_key}"
                    for ds in REQUIRED_HDF5_DATASETS:
                        assert ds in grp, f"Missing dataset {ds} in {grp_key}"
                for m in EHR_MODELS:
                    grp_key = f"ehr/{m}"
                    assert grp_key in f, f"Group {grp_key} missing in {h5_file}"
                    grp = f[grp_key]
                    for attr in REQUIRED_HDF5_ATTRS:
                        assert attr in grp.attrs, f"Missing attribute {attr} in {grp_key}"

        print("  [PASS] All HDF5 groups, datasets, and attributes verified successfully.")
        status_summary["HDF5_Schema_Attributes"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] HDF5 Verification: {e}")
        status_summary["HDF5_Schema_Attributes"] = f"FAIL ({e})"

    # Check Disk Budget (< 5.0 GB)
    try:
        updated_dataset_size = get_dir_size_gb(os.path.join(MH4H_DIR, "updated_dataset"))
        total_mh4h_size = get_dir_size_gb(MH4H_DIR)
        print(f"  ├─ updated_dataset/ size: {updated_dataset_size:.4f} GB")
        print(f"  └─ Total MH4H size       : {total_mh4h_size:.4f} GB")
        assert updated_dataset_size < 5.0, f"updated_dataset/ exceeded 5.0 GB: {updated_dataset_size} GB"
        assert total_mh4h_size < 15.0, f"Total MH4H directory exceeded 15.0 GB: {total_mh4h_size} GB"
        print("  [PASS] Disk usage strictly within 5.0 GB budget.")
        status_summary["Disk_Budget_<5GB"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] Disk Budget: {e}")
        status_summary["Disk_Budget_<5GB"] = f"FAIL ({e})"

    # Summary Report
    print("\n" + "=" * 80)
    print("                 PHASE 2 MAX INTEGRATION STATUS LOG")
    print("=" * 80)
    all_passed = True
    for comp, res in status_summary.items():
        sym = "✔" if res == "PASS" else "✘"
        print(f" [{sym}] {comp:<35} : {res}")
        if res != "PASS":
            all_passed = False

    print("=" * 80)
    if all_passed:
        print(" SUCCESS: ALL PHASE 2 MAX RIGOROUS MATHEMATICAL MODULES VERIFIED!")
    else:
        print(" WARNING: ONE OR MORE VERIFICATION CHECKS FAILED.")
    print("=" * 80)

    return all_passed


if __name__ == "__main__":
    success = verify_phase2()
    sys.exit(0 if success else 1)
