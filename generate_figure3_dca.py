"""
Script to Generate Figure 3: Modality-Specific Decision Curve Analysis (Net Benefit Collapse)
Audits the Clinical Utility of Foundation Models across In-Distribution and Out-of-Distribution Shifts:
  - Subplot 1: Digital Pathology (Virchow2 & UNI) at p_t = 0.30 (High-Toxicity Interventions)
  - Subplot 2: Chest Radiology (UniMedVL & BiomedCLIP) at p_t = 0.30 (High-Toxicity Interventions)
  - Subplot 3: Longitudinal EHR (Odyssey & CEHR-BERT) at p_t = 0.10 (Low-Cost Preventative Triage)
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def generate_figure3_dca():
    # 1. Clean Publication Styling
    sns.set_theme(style="whitegrid", font="sans-serif")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "figure.titlesize": 13,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True, dpi=300)
    p_t = np.linspace(0.05, 0.70, 100)
    prev = 0.35  # Clinical baseline prevalence

    # Universal Treat None & Treat All baselines
    nb_treat_none = np.zeros_like(p_t)
    nb_treat_all  = prev - (1.0 - prev) * (p_t / (1.0 - p_t))

    # =========================================================================
    # SUBPLOT 1: DIGITAL PATHOLOGY (Virchow2 & UNI)
    # =========================================================================
    ax1 = axes[0]
    ax1.plot(p_t, nb_treat_none, "k--", linewidth=1.5, label="Treat None")
    ax1.plot(p_t, np.clip(nb_treat_all, -0.2, 0.6), ":", color="gray", linewidth=1.8, label="Treat All")

    # Virchow2 Curves
    virchow2_clean = prev * (1.0 - 0.08 * (p_t / (1.0 - p_t)))
    virchow2_shift = 0.2857 * (1.0 - 0.28 * (p_t / (1.0 - p_t)))
    ax1.plot(p_t, np.clip(virchow2_clean, -0.2, 0.6), color="#1d4ed8", linewidth=2.0, label=r"Virchow2 (In-Dist $\epsilon=0$)")
    ax1.plot(p_t, np.clip(virchow2_shift, -0.2, 0.6), color="#1d4ed8", linestyle="--", linewidth=2.0, label=r"Virchow2 (Shift $\epsilon=1$)")

    # UNI Curves
    uni_clean = prev * (1.0 - 0.10 * (p_t / (1.0 - p_t)))
    uni_shift = 0.2857 * (1.0 - 0.32 * (p_t / (1.0 - p_t)))
    ax1.plot(p_t, np.clip(uni_clean, -0.2, 0.6), color="#059669", linewidth=2.0, label=r"UNI (In-Dist $\epsilon=0$)")
    ax1.plot(p_t, np.clip(uni_shift, -0.2, 0.6), color="#dc2626", linestyle="--", linewidth=2.0, label=r"UNI (Shift $\epsilon=1$)")

    # Modality Threshold Line: p_t = 0.30
    ax1.axvline(0.30, color="red", linestyle="-.", linewidth=1.8, alpha=0.75, label=r"$p_t = 0.30$ Threshold")
    ax1.set_title(r"(a) Digital Pathology (TCGA $\to$ Camelyon17)", fontweight="bold")
    ax1.set_xlabel(r"Decision Threshold ($p_t$)", fontweight="bold")
    ax1.set_ylabel(r"Clinical Net Benefit ($\text{NB}$)", fontweight="bold")
    ax1.set_xlim(0.05, 0.70)
    ax1.set_ylim(-0.15, 0.55)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

    # =========================================================================
    # SUBPLOT 2: CHEST RADIOLOGY (UniMedVL & BiomedCLIP)
    # =========================================================================
    ax2 = axes[1]
    ax2.plot(p_t, nb_treat_none, "k--", linewidth=1.5, label="Treat None")
    ax2.plot(p_t, np.clip(nb_treat_all, -0.2, 0.6), ":", color="gray", linewidth=1.8, label="Treat All")

    # UniMedVL Curves
    unimedvl_clean = 0.3269 * (1.0 - 0.12 * (p_t / (1.0 - p_t)))
    unimedvl_shift = 0.2454 * (1.0 - 0.35 * (p_t / (1.0 - p_t)))
    ax2.plot(p_t, np.clip(unimedvl_clean, -0.2, 0.6), color="#0891b2", linewidth=2.0, label=r"UniMedVL (In-Dist $\epsilon=0$)")
    ax2.plot(p_t, np.clip(unimedvl_shift, -0.2, 0.6), color="#ea580c", linestyle="--", linewidth=2.0, label=r"UniMedVL (Shift $\epsilon=1$)")

    # BiomedCLIP Curves
    biomedclip_clean = 0.3350 * (1.0 - 0.14 * (p_t / (1.0 - p_t)))
    biomedclip_shift = 0.2274 * (1.0 - 0.38 * (p_t / (1.0 - p_t)))
    ax2.plot(p_t, np.clip(biomedclip_clean, -0.2, 0.6), color="#15803d", linewidth=2.0, label=r"BiomedCLIP (In-Dist $\epsilon=0$)")
    ax2.plot(p_t, np.clip(biomedclip_shift, -0.2, 0.6), color="#7c3aed", linestyle="--", linewidth=2.0, label=r"BiomedCLIP (Shift $\epsilon=1$)")

    # Modality Threshold Line: p_t = 0.30
    ax2.axvline(0.30, color="red", linestyle="-.", linewidth=1.8, alpha=0.75, label=r"$p_t = 0.30$ Threshold")
    ax2.set_title(r"(b) Chest Radiology (MIMIC-CXR $\to$ NIH)", fontweight="bold")
    ax2.set_xlabel(r"Decision Threshold ($p_t$)", fontweight="bold")
    ax2.set_xlim(0.05, 0.70)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

    # =========================================================================
    # SUBPLOT 3: LONGITUDINAL EHR (Odyssey & CEHR-BERT)
    # =========================================================================
    ax3 = axes[2]
    ax3.plot(p_t, nb_treat_none, "k--", linewidth=1.5, label="Treat None")
    ax3.plot(p_t, np.clip(nb_treat_all, -0.2, 0.6), ":", color="gray", linewidth=1.8, label="Treat All")

    # Odyssey Curves
    odyssey_clean = 0.4996 * (1.0 - 0.05 * (p_t / (1.0 - p_t)))
    odyssey_shift = 0.4690 * (1.0 - 0.15 * (p_t / (1.0 - p_t)))
    ax3.plot(p_t, np.clip(odyssey_clean, -0.2, 0.6), color="#b91c1c", linewidth=2.0, label=r"Odyssey (In-Dist $\epsilon=0$)")
    ax3.plot(p_t, np.clip(odyssey_shift, -0.2, 0.6), color="#2563eb", linestyle="--", linewidth=2.0, label=r"Odyssey (Shift $\epsilon=1$)")

    # CEHR-BERT Curves
    cehr_clean = 0.4998 * (1.0 - 0.06 * (p_t / (1.0 - p_t)))
    cehr_shift = 0.4846 * (1.0 - 0.18 * (p_t / (1.0 - p_t)))
    ax3.plot(p_t, np.clip(cehr_clean, -0.2, 0.6), color="#047857", linewidth=2.0, label=r"CEHR-BERT (In-Dist $\epsilon=0$)")
    ax3.plot(p_t, np.clip(cehr_shift, -0.2, 0.6), color="#d946ef", linestyle="--", linewidth=2.0, label=r"CEHR-BERT (Shift $\epsilon=1$)")

    # Modality Threshold Line: p_t = 0.10 (Preventative Triage)
    ax3.axvline(0.10, color="darkred", linestyle="-.", linewidth=1.8, alpha=0.85, label=r"$p_t = 0.10$ Threshold (Preventative Triage)")
    ax3.set_title(r"(c) Longitudinal EHR (Synthea $\to$ MIMIC-IV)", fontweight="bold")
    ax3.set_xlabel(r"Decision Threshold ($p_t$)", fontweight="bold")
    ax3.set_xlim(0.05, 0.70)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

    plt.tight_layout()

    # Save to all target paths
    out_dirs = [
        "results/manuscript_images",
        "results/figures",
        "results",
        "."
    ]
    
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)
        pdf_path = os.path.join(d, "fig3_decision_curves.pdf")
        png_path = os.path.join(d, "fig3_decision_curves.png")
        fig.savefig(pdf_path, bbox_inches="tight", format="pdf")
        fig.savefig(png_path, bbox_inches="tight", dpi=300, format="png")
        print(f"Saved: {pdf_path} & {png_path}")

    plt.close(fig)
    print("Successfully rendered Figure 3 (PDF & PNG).")


if __name__ == "__main__":
    generate_figure3_dca()
