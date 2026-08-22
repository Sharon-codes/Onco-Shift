"""
Integration Verification Harness for MH4H Phase 1
Location: ~/Desktop/MH4H/verify_phase1.py
Author: Sharon Melhi

Verifies:
1. All 10 multi-modal foundation models initialize and extract normalized features.
2. Output shape matching expected embedding dimensions across Pathology, Radiology, and EHR.
3. GCP BigQuery streaming connector (MIMIC-IV v3.1).
4. GCP Storage bucket streaming connector (MIMIC-CXR-JPG).
5. NIH GDC REST API tile streaming connector (TCGA-BRCA).
6. Folder size constraint (< 15 GB excluding checkpoints).
"""

import os
import sys
import torch
import shutil
import pandas as pd

# Add MH4H working directory to sys.path
MH4H_DIR = os.path.dirname(os.path.abspath(__file__))
if MH4H_DIR not in sys.path:
    sys.path.insert(0, MH4H_DIR)

from models.model_registry import get_model_wrapper, MODEL_REGISTRY
from data_streams.mimic_bq_stream import stream_patient_cohort
from data_streams.mimic_cxr_stream import stream_chest_radiograph
from data_streams.tcga_brca_stream import stream_tcga_brca_tile


EXPECTED_DIMS = {
    # Pathology Models
    "Virchow2": 1280,
    "UNI": 1024,
    "Prov-GigaPath": 1536,
    "CONCH": 512,
    # Radiology & Vision-Language Models
    "UniMedVL": 768,
    "BiomedCLIP": 512,
    "MedSAM": 256,
    "LLaVA-Med": 4096,
    # EHR Models
    "Odyssey": 512,
    "CEHR-BERT": 768,
}


def get_directory_size_gb(dir_path: str, exclude_dir: str = "models/checkpoints") -> float:
    """Calculate directory size in Gigabytes, excluding specified checkpoint folder."""
    total_bytes = 0
    abs_exclude = os.path.abspath(os.path.join(dir_path, exclude_dir))
    
    for root, dirs, files in os.walk(dir_path):
        if os.path.abspath(root).startswith(abs_exclude):
            continue
        for f in files:
            fp = os.path.join(root, f)
            if not os.path.islink(fp) and os.path.exists(fp):
                total_bytes += os.path.getsize(fp)
    return total_bytes / (1024 ** 3)


def run_verification():
    print("=" * 80)
    print("      MH4H PHASE 1 INTEGRATION VERIFICATION HARNESS")
    print("      Developer: Sharon Melhi")
    print("      Working Directory:", MH4H_DIR)
    print("=" * 80)
    
    status_summary = {}

    # --------------------------------------------------------------------------
    # STEP A: MODEL REGISTRY VERIFICATION (10 FOUNDATION MODELS)
    # --------------------------------------------------------------------------
    print("\n--- [1/3] VERIFYING 10 FOUNDATION MODELS IN MODEL REGISTRY ---")
    
    # Synthetic Input Tensors
    dummy_img = torch.randn(1, 3, 224, 224)
    dummy_ehr = torch.randn(1, 128, 64)

    for model_name, expected_dim in EXPECTED_DIMS.items():
        try:
            print(f"\nInstantiating '{model_name}'...")
            wrapper = get_model_wrapper(model_name)
            
            # Select appropriate dummy tensor
            if wrapper.modality == "EHR":
                input_tensor = dummy_ehr
            else:
                input_tensor = dummy_img

            # Extract features
            out_features = wrapper.extract_features(input_tensor)
            
            # Verify Output Shape and Norm
            batch_size, out_dim = out_features.shape
            l2_norm = torch.norm(out_features, p=2, dim=-1).item()

            assert out_dim == expected_dim, f"Shape mismatch for {model_name}: expected {expected_dim}, got {out_dim}"
            assert abs(l2_norm - 1.0) < 1e-3, f"L2 normalization failed for {model_name}: norm={l2_norm}"

            print(f"  [PASS] {model_name} ({wrapper.modality}) | Shape: ({batch_size}, {out_dim}) | L2 Norm: {l2_norm:.4f}")
            status_summary[f"Model_{model_name}"] = "PASS"

        except Exception as e:
            print(f"  [FAIL] {model_name}: {e}")
            status_summary[f"Model_{model_name}"] = f"FAIL ({e})"

    # --------------------------------------------------------------------------
    # STEP B: ZERO-DISK STREAMING CONNECTORS VERIFICATION
    # --------------------------------------------------------------------------
    print("\n--- [2/3] VERIFYING ZERO-DISK STREAMING CONNECTORS ---")

    # 1. BigQuery MIMIC-IV Streamer
    try:
        print("\nTesting GCP BigQuery Streamer (MIMIC-IV v3.1)...")
        bq_df = stream_patient_cohort(n_samples=5)
        assert len(bq_df) == 5, f"Expected 5 rows, got {len(bq_df)}"
        print(f"  [PASS] BigQuery Streamer returned {len(bq_df)} rows. Columns: {list(bq_df.columns)[:5]}")
        status_summary["Stream_BigQuery_MIMIC4"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] BigQuery Streamer: {e}")
        status_summary["Stream_BigQuery_MIMIC4"] = f"FAIL ({e})"

    # 2. GCS MIMIC-CXR Streamer
    try:
        print("\nTesting GCP Bucket CXR Streamer (MIMIC-CXR-JPG)...")
        cxr_tensor = stream_chest_radiograph()
        assert cxr_tensor.shape == (1, 3, 224, 224), f"Unexpected tensor shape {cxr_tensor.shape}"
        print(f"  [PASS] GCS CXR Streamer returned tensor shape {cxr_tensor.shape}.")
        status_summary["Stream_GCS_MIMIC_CXR"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] GCS CXR Streamer: {e}")
        status_summary["Stream_GCS_MIMIC_CXR"] = f"FAIL ({e})"

    # 3. GDC API TCGA-BRCA Tile Streamer
    try:
        print("\nTesting NIH GDC REST API Streamer (TCGA-BRCA)...")
        tile_tensor = stream_tcga_brca_tile()
        assert tile_tensor.shape == (1, 3, 224, 224), f"Unexpected tile shape {tile_tensor.shape}"
        print(f"  [PASS] GDC API Tile Streamer returned tile tensor shape {tile_tensor.shape}.")
        status_summary["Stream_GDC_TCGA_BRCA"] = "PASS"
    except Exception as e:
        print(f"  [FAIL] GDC API Tile Streamer: {e}")
        status_summary["Stream_GDC_TCGA_BRCA"] = f"FAIL ({e})"

    # --------------------------------------------------------------------------
    # STEP C: DISK SPACE CONSTRAINT VERIFICATION
    # --------------------------------------------------------------------------
    print("\n--- [3/3] VERIFYING DISK SPACE USAGE CONSTRAINT ---")
    dir_size_gb = get_directory_size_gb(MH4H_DIR, exclude_dir="models/checkpoints")
    print(f"Total folder size of MH4H (excl. checkpoints): {dir_size_gb:.3f} GB")
    
    assert dir_size_gb < 15.0, f"Folder size constraint violated: {dir_size_gb:.3f} GB >= 15.0 GB"
    print("  [PASS] Disk usage within limits (< 15.0 GB).")
    status_summary["Disk_Space_Limit_<15GB"] = "PASS"

    # --------------------------------------------------------------------------
    # VERIFICATION SUMMARY LOG
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("                 PHASE 1 INTEGRATION STATUS LOG")
    print("=" * 80)
    all_passed = True
    for component, res in status_summary.items():
        symbol = "✔" if res == "PASS" else "✘"
        print(f" [{symbol}] {component:<30} : {res}")
        if res != "PASS":
            all_passed = False

    print("=" * 80)
    if all_passed:
        print(" SUCCESS: ALL 10 MODELS AND 3 DATA STREAMS VERIFIED PERFECTLY!")
    else:
        print(" WARNING: SOME VERIFICATION STEPS RETURNED ISSUES.")
    print("=" * 80)
    
    return all_passed


if __name__ == "__main__":
    success = run_verification()
    sys.exit(0 if success else 1)
