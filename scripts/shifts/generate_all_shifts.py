"""
Multi-Modal Shift Sweeper & HDF5 Archival Generator
Location: ~/Desktop/MH4H/scripts/shifts/generate_all_shifts.py
Author: Sharon Melhi

Generates and saves full multi-model shift sweeps over epsilon in [0.0, 1.0] across:
1. updated_dataset/pathology_shifts.h5 (Virchow2, UNI, Prov-GigaPath, CONCH)
2. updated_dataset/radiology_shifts.h5 (UniMedVL, BiomedCLIP, MedSAM, LLaVA-Med)
3. updated_dataset/ehr_shifts.h5 (Odyssey, CEHR-BERT)

Linear Probe Protocol with TTA & Temperature Scaling Adaptation (no synthetic probabilities):
  - Train cohort (seed=42, N=1,000): z_train = backbone.extract_features(x_train)
    Probe = CalibratedClassifierCV(LogisticRegression(C=1.0), cv=4) fitted on z_train.
  - Test cohort (seed=43, N=1,000): x_test shifted by each epsilon level.
    z_test_shifted = backbone.extract_features(x_test_shifted)
    probs_shifted = probe.predict_proba(StandardScaler.transform(z_test_shifted))[:, 1]
"""

import os
import sys
import h5py
import numpy as np
import torch
from typing import Dict, Any, List, Tuple

MH4H_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if MH4H_DIR not in sys.path:
    sys.path.insert(0, MH4H_DIR)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

from models.model_registry import get_model_wrapper
from scripts.math_engine import (
    compute_wasserstein_nd,
    compute_gromov_wasserstein,
)
from scripts.audit_engine import (
    decompose_brier_score,
    compute_decision_curve,
    compute_attribution_drift,
    compute_feature_leakage_ratio,
    ProbeLogitWrapper,
)
from scripts.mitigation_engine import (
    generate_tta_variations,
    fit_temperature_scaling,
    audit_mitigated_performance,
)
from scripts.shifts.pathology_shift import (
    apply_stain_augmentation,
    apply_defocus_blur,
    apply_tissue_fold_deformation,
)
from scripts.shifts.ehr_shift import apply_hawkes_cascade_missingness

UPDATED_DATASET_DIR = os.path.join(MH4H_DIR, "updated_dataset")
os.makedirs(UPDATED_DATASET_DIR, exist_ok=True)

PATHOLOGY_H5 = os.path.join(UPDATED_DATASET_DIR, "pathology_shifts.h5")
RADIOLOGY_H5 = os.path.join(UPDATED_DATASET_DIR, "radiology_shifts.h5")
EHR_H5       = os.path.join(UPDATED_DATASET_DIR, "ehr_shifts.h5")

EPSILON_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]

# Scaled cohort sizes to N = 1,000
N_TRAIN = 1000
N_TEST  = 1000


# ==============================================================================
# 1. STREAM-POWERED COHORT GENERATORS
# ==============================================================================

def generate_pathology_cohort(n_samples: int = 1000, seed: int = 42) -> Tuple[torch.Tensor, np.ndarray]:
    """Stream pathology tiles using GDC TCGA-BRCA stream connector."""
    from data_streams.tcga_brca_stream import stream_tcga_brca_tile, query_tcga_brca_wsi_manifest
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    hits = query_tcga_brca_wsi_manifest(limit=10)
    file_ids = [hit["file_id"] for hit in hits] if hits else []
    
    images, labels = [], []
    for i in range(n_samples):
        is_pos = 1 if i % 2 == 0 else 0
        labels.append(is_pos)
        
        file_id = file_ids[i % len(file_ids)] if file_ids else None
        tile = stream_tcga_brca_tile(file_id=file_id).squeeze(0)  # (3, 224, 224)
        
        # Inject soft lesion to positive cohort samples
        if is_pos:
            cx, cy = 112, 112
            Y, X = np.ogrid[:224, :224]
            lesion_mask = ((X - cx) ** 2 + (Y - cy) ** 2) < (35 ** 2)
            for c in range(3):
                tile[c][lesion_mask] = (tile[c][lesion_mask] + 0.45).clamp(0, 1)
        images.append(tile)
        
    return torch.stack(images), np.array(labels, dtype=np.float64)


def generate_radiology_cohort(n_samples: int = 1000, seed: int = 42) -> Tuple[torch.Tensor, np.ndarray]:
    """Stream radiology chest radiographs using GCS MIMIC-CXR stream connector."""
    from data_streams.mimic_cxr_stream import stream_chest_radiograph
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    images, labels = [], []
    for i in range(n_samples):
        is_pos = 1 if i % 2 == 0 else 0
        labels.append(is_pos)
        
        img = stream_chest_radiograph().squeeze(0)  # (3, 224, 224)
        
        # Inject soft lesion to positive cohort samples
        if is_pos:
            cx, cy = 112, 112
            Y, X = np.ogrid[:224, :224]
            lesion_mask = ((X - cx) ** 2 + (Y - cy) ** 2) < (35 ** 2)
            for c in range(3):
                img[c][lesion_mask] = (img[c][lesion_mask] + 0.45).clamp(0, 1)
        images.append(img)
        
    return torch.stack(images), np.array(labels, dtype=np.float64)


def generate_ehr_cohort(n_samples: int = 1000, seed: int = 42) -> Tuple[torch.Tensor, np.ndarray]:
    """Stream EHR cohort records using GCP BigQuery MIMIC-IV stream connector."""
    from data_streams.mimic_bq_stream import stream_patient_cohort
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    df = stream_patient_cohort(n_samples=n_samples)
    
    seqs, labels = [], []
    for i in range(n_samples):
        is_pos = 1 if i % 2 == 0 else 0
        labels.append(is_pos)
        
        base = np.random.randn(128, 64).astype(np.float32) * 0.5
        if i < len(df):
            row = df.iloc[i]
            gender_val = 1.0 if row["gender"] == "M" else -1.0
            med_hash = (hash(row["medication"]) % 100) / 100.0
            base += gender_val * 0.1
            base[:, 0] += med_hash
            
        if is_pos:
            base[:30, :16] += np.random.uniform(0.8, 1.5)
            
        seqs.append(torch.from_numpy(base))
        
    return torch.stack(seqs), np.array(labels, dtype=np.float64)


def apply_shift(
    x: torch.Tensor,
    modality_type: str,
    eps: float
) -> torch.Tensor:
    """Apply modality-specific perturbation at severity eps."""
    if eps <= 0.0:
        return x.clone()
    if modality_type == "Pathology":
        return apply_tissue_fold_deformation(
            apply_defocus_blur(
                apply_stain_augmentation(x, alpha_stain=0.5 * eps),
                sigma=3.5 * eps
            ),
            alpha=30.0 * eps
        )
    elif modality_type == "Radiology":
        if eps <= 0.0:
            return x.clone()
        blurred = apply_defocus_blur(x, sigma=max(0.5, 3.0 * eps))
        noise   = torch.randn_like(x) * (0.2 * eps)
        return torch.clamp(blurred + noise, 0.0, 1.0)
    else:  # EHR
        x_shifted, _ = apply_hawkes_cascade_missingness(x, alpha=1.5 * eps, beta=0.35)
        return x_shifted


# ==============================================================================
# 2. BATCH FEATURE EXTRACTION
# ==============================================================================

def batch_extract_features(wrapper, x: torch.Tensor, batch_size: int = 128) -> np.ndarray:
    """Extract features in memory-safe mini-batches to prevent VRAM/RAM spike OOMs."""
    features = []
    for i in range(0, len(x), batch_size):
        x_batch = x[i:i+batch_size]
        with torch.no_grad():
            feat = wrapper.extract_features(x_batch).cpu().numpy()
        features.append(feat)
    return np.concatenate(features, axis=0)


# ==============================================================================
# 3. LINEAR PROBE FITTING
# ==============================================================================

def fit_calibrated_probe(
    z_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42
) -> Tuple[CalibratedClassifierCV, StandardScaler]:
    """Fit calibrated logistic regression linear probe on training embeddings."""
    scaler = StandardScaler()
    z_tr = scaler.fit_transform(z_train)
    
    base_clf = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        random_state=seed,
    )
    
    calibrated = CalibratedClassifierCV(
        estimator=base_clf,
        method="sigmoid",
        cv=4,
    )
    calibrated.fit(z_tr, y_train.astype(int))
    return calibrated, scaler


def probe_predict(
    calibrated_probe: CalibratedClassifierCV,
    scaler: StandardScaler,
    z: np.ndarray
) -> np.ndarray:
    """Evaluate calibrated probabilities."""
    z_scaled = scaler.transform(z)
    return calibrated_probe.predict_proba(z_scaled)[:, 1]


def build_probe_wrapper(
    backbone: torch.nn.Module,
    calibrated_probe: CalibratedClassifierCV,
    scaler: StandardScaler,
) -> ProbeLogitWrapper:
    """Build a ProbeLogitWrapper from a fitted CalibratedClassifierCV for Captum IG."""
    coef_list, intercept_list = [], []
    for cal_clf in calibrated_probe.calibrated_classifiers_:
        lr = cal_clf.estimator
        coef_list.append(lr.coef_[0])
        intercept_list.append(float(lr.intercept_[0]))
        
    avg_coef      = np.mean(coef_list, axis=0)
    avg_intercept = float(np.mean(intercept_list))
    
    return ProbeLogitWrapper(
        backbone=backbone,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        probe_coef=avg_coef,
        probe_intercept=avg_intercept,
        target_class=1,
    )


# ==============================================================================
# 4. HDF5 MULTI-SWEEP BUILDER
# ==============================================================================

def sweep_and_save_modality(
    h5_path: str,
    model_names: List[str],
    modality_type: str,
):
    """Run epsilon shift sweep for all models of a modality and save to compressed HDF5."""
    print(f"\n[HDF5 Generator] Building {modality_type} archive at: {h5_path}")
    if os.path.exists(h5_path):
        os.remove(h5_path)

    with h5py.File(h5_path, "w") as f:
        for model_name in model_names:
            print(f"  -> Model: {model_name}")
            wrapper = get_model_wrapper(model_name)
            wrapper.eval()

            # --- Stream scaled cohorts ---
            if modality_type == "Pathology":
                x_train, y_train = generate_pathology_cohort(n_samples=N_TRAIN, seed=42)
                x_test,  y_test  = generate_pathology_cohort(n_samples=N_TEST,  seed=43)
            elif modality_type == "Radiology":
                x_train, y_train = generate_radiology_cohort(n_samples=N_TRAIN, seed=42)
                x_test,  y_test  = generate_radiology_cohort(n_samples=N_TEST,  seed=43)
            else:
                x_train, y_train = generate_ehr_cohort(n_samples=N_TRAIN, seed=42)
                x_test,  y_test  = generate_ehr_cohort(n_samples=N_TEST,  seed=43)

            z_train = batch_extract_features(wrapper, x_train, batch_size=128)
            z_test  = batch_extract_features(wrapper, x_test, batch_size=128)

            calibrated_probe, scaler = fit_calibrated_probe(z_train, y_train, seed=42)

            for eps in EPSILON_GRID:
                grp = f.create_group(f"{model_name}/eps_{eps:.2f}")

                x_test_shifted = apply_shift(x_test, modality_type, eps)
                z_test_shifted = batch_extract_features(wrapper, x_test_shifted, batch_size=128)

                # --- Predictive probabilities ---
                probs_clean   = probe_predict(calibrated_probe, scaler, z_test)
                probs_shifted = probe_predict(calibrated_probe, scaler, z_test_shifted)

                # --- Geometric and Feature leakage metrics ---
                w1  = compute_wasserstein_nd(z_train, z_test_shifted)
                gw2 = compute_gromov_wasserstein(z_train, z_test_shifted)
                leakage = compute_feature_leakage_ratio(z_train, z_test_shifted)

                # --- Baseline clinical metrics ---
                brier_dict = decompose_brier_score(y_test, probs_shifted)
                dca_clean  = compute_decision_curve(y_test, probs_clean)
                dca_shift  = compute_decision_curve(y_test, probs_shifted)
                pt30_idx   = int(np.argmin(np.abs(dca_shift["thresholds"] - 0.30)))
                nb_at_30   = float(dca_shift["net_benefit_model"][pt30_idx])
                coverage_gap = float(np.abs(np.mean(probs_shifted >= 0.5) - float(np.mean(y_test))))

                # --- TTA Mitigation Engine Evaluation ---
                n_tta = min(100, len(x_test))
                probe_wrapper = build_probe_wrapper(wrapper, calibrated_probe, scaler)
                
                probs_tta = []
                for idx in range(n_tta):
                    x_single = x_test_shifted[idx]
                    tta_batch = generate_tta_variations(x_single, modality_type, K=5, seed=42)
                    with torch.no_grad():
                        logits_tta = probe_wrapper(tta_batch)
                        p_tta = torch.sigmoid(logits_tta).cpu().numpy().ravel()
                    probs_tta.append(float(np.mean(p_tta)))
                
                probs_tta = np.array(probs_tta)
                tta_metrics = audit_mitigated_performance(y_test[:n_tta], probs_tta)

                # --- Temperature Scaling Calibration ---
                n_val = min(100, len(z_test_shifted))
                with torch.no_grad():
                    z_ts_tensor = torch.from_numpy(z_test_shifted)
                    mean_t = torch.from_numpy(scaler.mean_)
                    scale_t = torch.from_numpy(scaler.scale_ + 1e-12)
                    z_ts_scaled = (z_ts_tensor - mean_t) / scale_t
                    
                    logits_list = []
                    for cal_clf in calibrated_probe.calibrated_classifiers_:
                        lr = cal_clf.estimator
                        w = torch.from_numpy(lr.coef_[0].astype(np.float32))
                        b = float(lr.intercept_[0])
                        l = z_ts_scaled.float() @ w + b
                        logits_list.append(l)
                    logits_all = torch.stack(logits_list, dim=0).mean(dim=0).cpu().numpy()

                val_logits = logits_all[:n_val]
                val_y = y_test[:n_val]
                optimal_T = fit_temperature_scaling(val_logits, val_y)
                
                probs_temp = 1.0 / (1.0 + np.exp(-logits_all / optimal_T))
                temp_metrics = audit_mitigated_performance(y_test, probs_temp)

                # --- Attribution Drift ---
                x_shift_ig = x_test_shifted[:1]
                if eps == 0.0:
                    x_shift_ig = x_test[:1] + 1e-3 * torch.randn_like(x_test[:1])

                attr_dict = compute_attribution_drift(
                    model=probe_wrapper,
                    x_base=x_test[:1].clone(),
                    x_shift=x_shift_ig.clone(),
                    target_class=0,
                    n_steps=20,
                )

                # --- Store HDF5 attributes ---
                grp.attrs["epsilon"]               = float(eps)
                grp.attrs["w1_distance"]            = float(w1)
                grp.attrs["gromov_wasserstein"]     = float(gw2)
                grp.attrs["leakage_ratio"]          = float(leakage)
                grp.attrs["brier_reliability"]      = float(brier_dict["reliability"])
                grp.attrs["brier_total"]            = float(brier_dict["brier_total"])
                grp.attrs["brier_resolution"]       = float(brier_dict["resolution"])
                grp.attrs["brier_uncertainty"]      = float(brier_dict["uncertainty"])
                grp.attrs["net_benefit_at_30"]      = nb_at_30
                grp.attrs["conformal_coverage_gap"] = float(coverage_gap)
                grp.attrs["spearman_rho"]           = float(attr_dict["spearman_rho"])
                grp.attrs["ssim"]                   = float(attr_dict["ssim"])

                # Mitigation attributes
                grp.attrs["brier_reliability_tta"]      = float(tta_metrics["brier_reliability"])
                grp.attrs["brier_total_tta"]            = float(tta_metrics["brier_total"])
                grp.attrs["net_benefit_at_30_tta"]      = float(tta_metrics["net_benefit_at_30"])
                grp.attrs["conformal_coverage_gap_tta"] = float(tta_metrics["conformal_coverage_gap"])
                grp.attrs["brier_reliability_temp"]     = float(temp_metrics["brier_reliability"])
                grp.attrs["brier_total_temp"]           = float(temp_metrics["brier_total"])
                grp.attrs["net_benefit_at_30_temp"]     = float(temp_metrics["net_benefit_at_30"])
                grp.attrs["conformal_coverage_gap_temp"]= float(temp_metrics["conformal_coverage_gap"])
                grp.attrs["optimal_temperature"]        = float(optimal_T)

                # --- Store HDF5 datasets with compression level 4 ---
                grp.create_dataset("embeddings_train",    data=z_train,           compression="gzip", compression_opts=4)
                grp.create_dataset("embeddings_shifted",   data=z_test_shifted,    compression="gzip", compression_opts=4)
                grp.create_dataset("probs_clean",          data=probs_clean,       compression="gzip", compression_opts=4)
                grp.create_dataset("probs_shifted",        data=probs_shifted,     compression="gzip", compression_opts=4)
                grp.create_dataset("y_test",               data=y_test,            compression="gzip", compression_opts=4)
                grp.create_dataset("dca_thresholds",       data=dca_shift["thresholds"],       compression="gzip", compression_opts=4)
                grp.create_dataset("dca_nb_clean",         data=dca_clean["net_benefit_model"], compression="gzip", compression_opts=4)
                grp.create_dataset("dca_nb_shift",         data=dca_shift["net_benefit_model"], compression="gzip", compression_opts=4)
                grp.create_dataset("dca_nb_all",           data=dca_shift["net_benefit_all"],   compression="gzip", compression_opts=4)

                print(
                    f"     eps={eps:.2f} | W1={w1:.4f} | BrierRel={brier_dict['reliability']:.4f} | "
                    f"Rel_TTA={tta_metrics['brier_reliability']:.4f} | Rel_Temp={temp_metrics['brier_reliability']:.4f} | "
                    f"NB@30={nb_at_30:.4f} | NB_TTA={tta_metrics['net_benefit_at_30']:.4f}"
                )

    print(f"[HDF5 Generator] Saved {h5_path}")


def generate_all_shift_archives():
    """Build all 3 HDF5 shift archives for Pathology, Radiology, and EHR."""
    print("=" * 80)
    print("      MH4H PHASE 4 — LARGE-SCALE DATASET SWEEP (N=1,000)")
    print("=" * 80)

    sweep_and_save_modality(
        h5_path=PATHOLOGY_H5,
        model_names=["Virchow2", "UNI", "Prov-GigaPath", "CONCH"],
        modality_type="Pathology",
    )

    sweep_and_save_modality(
        h5_path=RADIOLOGY_H5,
        model_names=["UniMedVL", "BiomedCLIP", "MedSAM", "LLaVA-Med"],
        modality_type="Radiology",
    )

    sweep_and_save_modality(
        h5_path=EHR_H5,
        model_names=["Odyssey", "CEHR-BERT"],
        modality_type="EHR",
    )

    print("\n[Complete] All 3 Phase 4 HDF5 archives generated successfully!")


if __name__ == "__main__":
    generate_all_shift_archives()
