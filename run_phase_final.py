"""
Phase Final Master Verification & Compilation Harness
Location: ~/Desktop/MH4H/run_phase_final.py
Author: Sharon Melhi
Target Venue: Machine Learning for Health (ML4H) Proceedings Track
"""

import os
import sys
import subprocess

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
IMAGE_DIR = os.path.join(RESULTS_DIR, "manuscript_images")
MANUSCRIPT_PATH = os.path.join(RESULTS_DIR, "manuscript.tex")
FIGURES_SCRIPT = os.path.join(BASE_DIR, "scripts", "compile_manuscript_figures.py")
MANUSCRIPT_SCRIPT = os.path.join(BASE_DIR, "scripts", "compile_final_manuscript.py")

MANDATORY_FIGURES = [
    "fig1_overview_architecture.pdf",
    "fig2_brier_decomposition.pdf",
    "fig3_decision_curves.pdf",
    "fig4_activation_patching.pdf",
    "fig5_mitigation_recovery.pdf"
]


def run_command(cmd, desc):
    print(f"\n[Execution] {desc} ...")
    res = subprocess.run([sys.executable, cmd], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr)
        raise RuntimeError(f"Step failed: {desc}")


def main():
    print("=" * 80)
    print("ONCOSHIFT: ML4H PROCEEDINGS PHASE FINAL COMPILATION & VERIFICATION")
    print(f"Author: Sharon Melhi")
    print(f"Working Directory: {BASE_DIR}")
    print("=" * 80)

    # 1. Ensure directory exists
    os.makedirs(IMAGE_DIR, exist_ok=True)
    print(f"[Check] Verified image directory: {IMAGE_DIR}")

    # 2. Compile Figure Assets
    run_command(FIGURES_SCRIPT, "Compiling 5 Publication Vector Figures")

    # 3. Compile LaTeX Manuscript
    run_command(MANUSCRIPT_SCRIPT, "Compiling ML4H Proceedings LaTeX Manuscript")

    # 4. Assert All Figures Exist
    print("\n[Verification] Verifying Vector Figure Artifacts...")
    for fig_name in MANDATORY_FIGURES:
        fig_path = os.path.join(IMAGE_DIR, fig_name)
        assert os.path.exists(fig_path), f"Missing mandatory figure: {fig_path}"
        size_kb = os.path.getsize(fig_path) / 1024
        print(f"  [OK] {fig_name} ({size_kb:.1f} KB)")

    # 5. Assert Manuscript Exists and Meets Word Count
    print("\n[Verification] Verifying Manuscript Word Count & Layout...")
    assert os.path.exists(MANUSCRIPT_PATH), f"Missing manuscript at {MANUSCRIPT_PATH}"
    
    with open(MANUSCRIPT_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    words = [w for w in content.split() if not w.startswith("\\") and len(w) > 1]
    word_count = len(words)
    print(f"  [OK] manuscript.tex exists ({len(content):,} characters, ~{word_count:,} words)")
    assert word_count >= 3500, f"Manuscript word count ({word_count}) below 3,500 requirement!"

    print("\n" + "=" * 80)
    print("ML4H Proceedings Submission Package Ready: Manuscript (ML4H Template Format) and 5 vectorized figures compiled successfully under ~/Desktop/MH4H/results/.")
    print("=" * 80)


if __name__ == "__main__":
    main()
