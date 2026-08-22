#!/usr/bin/env python3
"""
run_phase3.py — MH4H Phase 3 Orchestrator
Author: Sharon Melhi

Runs the full Phase 3 pipeline end-to-end:
  1. Generate / regenerate all 3 HDF5 shift archives (pathology, radiology, ehr)
  2. Re-render all publication-quality figures (fig1, fig2, fig3) and LaTeX tables
  3. Run Phase 3 verification checks
"""
import os
import sys
import time

MH4H_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, MH4H_DIR)


def step(header: str):
    print("\n" + "=" * 70)
    print(f"  {header}")
    print("=" * 70)


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1: Regenerate HDF5 shift archives
# ──────────────────────────────────────────────────────────────────────────────
step("STEP 1 / 3 — Generating multi-modal HDF5 shift archives")
t0 = time.time()

from scripts.shifts.generate_all_shifts import generate_all_shift_archives
generate_all_shift_archives()

print(f"\n[Done] Archive generation took {time.time() - t0:.1f}s")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2: Re-render paper assets (figures + LaTeX table)
# ──────────────────────────────────────────────────────────────────────────────
step("STEP 2 / 3 — Rendering publication-quality figures and LaTeX table")
t1 = time.time()

from scripts.generate_paper_assets import generate_all_paper_assets
generate_all_paper_assets()

print(f"\n[Done] Paper asset rendering took {time.time() - t1:.1f}s")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3: Run verification checks
# ──────────────────────────────────────────────────────────────────────────────
step("STEP 3 / 3 — Running Phase 3 verification checks")
t2 = time.time()

import importlib.util

verify_path = os.path.join(MH4H_DIR, "verify_phase3.py")
spec = importlib.util.spec_from_file_location("verify_phase3", verify_path)
verify_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_mod)

print(f"\n[Done] Verification took {time.time() - t2:.1f}s")


# ──────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ──────────────────────────────────────────────────────────────────────────────
step("PHASE 3 COMPLETE")
total = time.time() - t0
print(f"  Total wall time: {total:.1f}s ({total/60:.1f} min)")
print("\n  Generated artifacts:")
results_dir = os.path.join(MH4H_DIR, "results")
for root, dirs, files in os.walk(results_dir):
    for fn in sorted(files):
        fpath = os.path.join(root, fn)
        size_kb = os.path.getsize(fpath) / 1024
        rel = os.path.relpath(fpath, MH4H_DIR)
        print(f"    {rel}  ({size_kb:.1f} KB)")
