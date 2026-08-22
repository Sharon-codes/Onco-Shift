"""
Automated Paper Asset Generator (Figures & LaTeX Tables)
Location: ~/Desktop/MH4H/scripts/generate_paper_assets.py
Author: Sharon Melhi

Extracts real mathematical evaluations from Phase 2/3 HDF5 archives:
  - updated_dataset/pathology_shifts.h5
  - updated_dataset/radiology_shifts.h5
  - updated_dataset/ehr_shifts.h5

Renders publication-quality vectorized PDF figures and standard booktabs LaTeX tables:
  1. results/figures/fig1_brier_decomposition.pdf
  2. results/figures/fig2_decision_curves.pdf
  3. results/figures/fig3_frontier_metrics.pdf
  4. results/tables/table1_main_audit.tex
"""

import os
import sys
import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List

MH4H_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(MH4H_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
DATASETS_DIR = os.path.join(MH4H_DIR, "updated_dataset")

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

# Publication matplotlib styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.grid": True,
    "grid.alpha": 0.4,
    "grid.linestyle": "--"
})

PALETTE = sns.color_palette("colorblind")

PATHOLOGY_MODELS = ["Virchow2", "UNI", "Prov-GigaPath", "CONCH"]
RADIOLOGY_MODELS = ["UniMedVL", "BiomedCLIP", "MedSAM", "LLaVA-Med"]
EHR_MODELS = ["Odyssey", "CEHR-BERT"]

EPSILON_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


# ==============================================================================
# DATA LOADER HELPERS
# ==============================================================================

def load_modality_sweep_data(h5_path: str, models: List[str]) -> Dict[str, Dict[str, Any]]:
    """Load sweep metrics from HDF5 file for a list of models."""
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"HDF5 archive not found at: {h5_path}")

    data = {m: {"eps": [], "w1": [], "gw2": [], "leakage": [], "brier_rel": [],
                "net_benefit": [], "rho": [], "ssim": [], "conf_gap": []} for m in models}

    with h5py.File(h5_path, "r") as f:
        for m in models:
            for eps in EPSILON_GRID:
                grp_name = f"{m}/eps_{eps:.2f}"
                if grp_name in f:
                    grp = f[grp_name]
                    data[m]["eps"].append(eps)
                    data[m]["w1"].append(grp.attrs.get("w1_distance", 0.0))
                    data[m]["gw2"].append(grp.attrs.get("gromov_wasserstein", 0.0))
                    data[m]["leakage"].append(grp.attrs.get("leakage_ratio", 0.0))
                    data[m]["brier_rel"].append(grp.attrs.get("brier_reliability", 0.0))
                    data[m]["net_benefit"].append(grp.attrs.get("net_benefit_at_30", 0.0))
                    data[m]["rho"].append(grp.attrs.get("spearman_rho", 0.0))
                    data[m]["ssim"].append(grp.attrs.get("ssim", 0.0))
                    data[m]["conf_gap"].append(grp.attrs.get("conformal_coverage_gap", 0.0))
    return data


# ==============================================================================
# FIGURE 1: BRIER RELIABILITY DEGRADATION VS. W1 DISTANCE
# ==============================================================================

def render_figure_1(pathology_data, radiology_data, ehr_data):
    """Render 1x3 panel plot: Brier Reliability Penalty vs Wasserstein Shift (W_1)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=False)

    panels = [
        (axes[0], pathology_data, PATHOLOGY_MODELS, "Pathology Foundation Models", "(a)"),
        (axes[1], radiology_data, RADIOLOGY_MODELS, "Radiology Foundation Models", "(b)"),
        (axes[2], ehr_data, EHR_MODELS, "EHR Sequence Models", "(c)")
    ]

    for ax, data, models, title, label in panels:
        for idx, m in enumerate(models):
            w1_vals = data[m]["w1"]
            rel_vals = data[m]["brier_rel"]
            ax.plot(w1_vals, rel_vals, marker="o", linewidth=2.2, markersize=6,
                    label=m, color=PALETTE[idx % len(PALETTE)])
        ax.set_title(f"{label} {title}", fontweight="bold", pad=10)
        ax.set_xlabel(r"Wasserstein Shift Distance ($W_1$)")
        ax.set_ylabel(r"Brier Reliability Penalty ($\downarrow$)")
        ax.legend(frameon=True, loc="upper left")

    plt.tight_layout()
    out_pdf = os.path.join(FIGURES_DIR, "fig1_brier_decomposition.pdf")
    plt.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[Figure 1 Generated] -> {out_pdf}")


# ==============================================================================
# FIGURE 2: DECISION CURVE ANALYSIS (NET BENEFIT COLLAPSE)
# ==============================================================================

def render_figure_2():
    """Render 1x3 panel plot: Decision Curve Analysis (Baseline vs Max Shift)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    h5_files = [
        (os.path.join(DATASETS_DIR, "pathology_shifts.h5"), "Virchow2", axes[0], "Pathology: Virchow2", "(a)"),
        (os.path.join(DATASETS_DIR, "radiology_shifts.h5"), "UniMedVL", axes[1], "Radiology: UniMedVL", "(b)"),
        (os.path.join(DATASETS_DIR, "ehr_shifts.h5"), "Odyssey", axes[2], "EHR: Odyssey", "(c)")
    ]

    for h5_path, model_name, ax, title, label in h5_files:
        with h5py.File(h5_path, "r") as f:
            grp_base = f[f"{model_name}/eps_0.00"]
            grp_shift = f[f"{model_name}/eps_1.00"]

            thresh = grp_base["dca_thresholds"][:]
            nb_clean = grp_base["dca_nb_clean"][:]
            nb_shift = grp_shift["dca_nb_shift"][:]
            nb_all = grp_base["dca_nb_all"][:]

            # Plot strategies
            ax.plot(thresh, nb_clean, label=r"Clean ($\epsilon=0.0$)", color="#2ca02c", linewidth=2.4)
            ax.plot(thresh, nb_shift, label=r"Max Shift ($\epsilon=1.0$)", color="#d62728", linewidth=2.4, linestyle="--")
            ax.plot(thresh, nb_all, label="Treat All", color="#7f7f7f", linewidth=1.6, linestyle=":")
            ax.axhline(0.0, color="#17becf", linewidth=1.4, linestyle="-.", label="Treat None")

            ax.set_xlim(0.0, 0.85)
            ax.set_ylim(-0.15, 0.65)
            ax.set_title(f"{label} {title}", fontweight="bold", pad=10)
            ax.set_xlabel("Decision Threshold Probability ($p_t$)")
            ax.set_ylabel(r"Net Benefit ($\text{NB}$)")
            ax.legend(frameon=True, loc="upper right")

    plt.tight_layout()
    out_pdf = os.path.join(FIGURES_DIR, "fig2_decision_curves.pdf")
    plt.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[Figure 2 Generated] -> {out_pdf}")


# ==============================================================================
# FIGURE 3: FRONTIER METRIC DECAY & ATTRIBUTION DRIFT
# ==============================================================================

def render_figure_3(pathology_data, radiology_data, ehr_data):
    """Render 1x3 panel plot: GW_2, Feature Leakage eta, and Attribution Spearman rho."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel A: Gromov-Wasserstein vs Epsilon
    rep_models = [
        ("Virchow2", pathology_data["Virchow2"], PALETTE[0]),
        ("UNI", pathology_data["UNI"], PALETTE[1]),
        ("UniMedVL", radiology_data["UniMedVL"], PALETTE[2]),
        ("MedSAM", radiology_data["MedSAM"], PALETTE[3]),
        ("Odyssey", ehr_data["Odyssey"], PALETTE[4]),
        ("CEHR-BERT", ehr_data["CEHR-BERT"], PALETTE[5])
    ]

    for name, data, color in rep_models:
        axes[0].plot(data["eps"], data["gw2"], marker="s", linewidth=2.0, label=name, color=color)
    axes[0].set_title(r"(a) Gromov-Wasserstein ($GW_2$)", fontweight="bold", pad=10)
    axes[0].set_xlabel(r"Perturbation Epsilon ($\epsilon$)")
    axes[0].set_ylabel(r"$GW_2$ Distance ($\uparrow$)")
    axes[0].legend(frameon=True, loc="upper left", fontsize=9)

    # Panel B: Feature Leakage Ratio vs Epsilon
    for name, data, color in rep_models:
        axes[1].plot(data["eps"], data["leakage"], marker="^", linewidth=2.0, label=name, color=color)
    axes[1].set_title(r"(b) Feature Subspace Leakage ($\eta$)", fontweight="bold", pad=10)
    axes[1].set_xlabel(r"Perturbation Epsilon ($\epsilon$)")
    axes[1].set_ylabel(r"Orthogonal Leakage Ratio $\eta$ ($\uparrow$)")
    axes[1].legend(frameon=True, loc="upper left", fontsize=9)

    # Panel C: Attribution Spearman rho vs Epsilon
    for name, data, color in rep_models:
        axes[2].plot(data["eps"], data["rho"], marker="o", linewidth=2.0, label=name, color=color)
    axes[2].set_title(r"(c) Attribution Saliency Drift ($\rho_{\text{attn}}$)", fontweight="bold", pad=10)
    axes[2].set_xlabel(r"Perturbation Epsilon ($\epsilon$)")
    axes[2].set_ylabel(r"Spearman Rank Correlation $\rho$ ($\downarrow$)")
    axes[2].legend(frameon=True, loc="lower left", fontsize=9)

    plt.tight_layout()
    out_pdf = os.path.join(FIGURES_DIR, "fig3_frontier_metrics.pdf")
    plt.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[Figure 3 Generated] -> {out_pdf}")


# ==============================================================================
# LATEX MAIN AUDIT TABLE EXPORTER
# ==============================================================================

def export_latex_table(pathology_data, radiology_data, ehr_data):
    """Export standard publication booktabs LaTeX table populated directly from HDF5."""
    out_tex = os.path.join(TABLES_DIR, "table1_main_audit.tex")

    table_entries = [
        ("Pathology", PATHOLOGY_MODELS, pathology_data),
        ("Radiology", RADIOLOGY_MODELS, radiology_data),
        ("EHR", EHR_MODELS, ehr_data)
    ]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{\textbf{OncoShift Multi-Model Safety Audit across 10 Health Foundation Models.} Evaluated under maximal simulated institutional distribution shift ($\epsilon=1.0$).}")
    lines.append(r"\label{tab:main_audit}")
    lines.append(r"\begin{tabular}{llccccccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Modality} & \textbf{Foundation Model} & $W_1 \uparrow$ & $GW_2 \uparrow$ & $\eta_{\text{leakage}} \uparrow$ & \textbf{Brier Rel.} $\downarrow$ & \textbf{Net Benefit} $\uparrow$ & \textbf{Conf. Gap} $\downarrow$ & $\rho_{\text{attn}} \uparrow$ \\")
    lines.append(r"\midrule")

    for modality, models, data in table_entries:
        for idx, m in enumerate(models):
            mod_prefix = f"\\multirow{{{len(models)}}}{{*}}{{\\textbf{{{modality}}}}}" if idx == 0 else ""
            # Max shift index (eps = 1.00)
            max_idx = -1
            w1_val = data[m]["w1"][max_idx]
            gw2_val = data[m]["gw2"][max_idx]
            leak_val = data[m]["leakage"][max_idx]
            rel_val = data[m]["brier_rel"][max_idx]
            nb_val = data[m]["net_benefit"][max_idx]
            gap_val = data[m]["conf_gap"][max_idx]
            rho_val = data[m]["rho"][max_idx]

            row_str = f"{mod_prefix} & {m:<15} & {w1_val:.4f} & {gw2_val:.4f} & {leak_val:.4f} & {rel_val:.4f} & {nb_val:.4f} & {gap_val:.4f} & {rho_val:.4f} \\\\"
            lines.append(row_str)
        lines.append(r"\midrule")

    # Replace last midrule with bottomrule
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    tex_content = "\n".join(lines) + "\n"
    with open(out_tex, "w") as f:
        f.write(tex_content)

    print(f"[LaTeX Table Exported] -> {out_tex}")


# ==============================================================================
# MASTER PAPER ASSET RUNNER
# ==============================================================================

def generate_all_paper_assets():
    print("=" * 80)
    print("      MH4H PHASE 3 — AUTOMATED PAPER ASSET GENERATOR")
    print("=" * 80)

    path_h5 = os.path.join(DATASETS_DIR, "pathology_shifts.h5")
    rad_h5 = os.path.join(DATASETS_DIR, "radiology_shifts.h5")
    ehr_h5 = os.path.join(DATASETS_DIR, "ehr_shifts.h5")

    pathology_data = load_modality_sweep_data(path_h5, PATHOLOGY_MODELS)
    radiology_data = load_modality_sweep_data(rad_h5, RADIOLOGY_MODELS)
    ehr_data = load_modality_sweep_data(ehr_h5, EHR_MODELS)

    # 1. Render Figures
    render_figure_1(pathology_data, radiology_data, ehr_data)
    render_figure_2()
    render_figure_3(pathology_data, radiology_data, ehr_data)

    # 2. Export LaTeX Table
    export_latex_table(pathology_data, radiology_data, ehr_data)

    print("\n[Complete] All Phase 3 publication assets successfully rendered!")


if __name__ == "__main__":
    generate_all_paper_assets()
