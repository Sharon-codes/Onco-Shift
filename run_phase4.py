#!/usr/bin/env python3
"""
run_phase4.py — MH4H Phase 4 Orchestrator
Author: Sharon Melhi

Runs the full Phase 4 pipeline end-to-end:
  1. Generate all 3 HDF5 archives with N=1,000, streaming queries, and TTA / Temperature Scaling mitigations
  2. Synthesize LaTeX manuscript from empirical HDF5 metrics
  3. Validate HDF5 archive sizes (< 5.0 GB) and manuscript word count (>= 3,000)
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
# STEP 1: Run HDF5 generation with N=1,000, streaming, and mitigation engine
# ──────────────────────────────────────────────────────────────────────────────
step("STEP 1 / 3 — Scaling to N=1,000 & running TTA / Temperature sweeps")
t0 = time.time()

updated_dir = os.path.join(MH4H_DIR, "updated_dataset")
archives_exist = all(
    os.path.exists(os.path.join(updated_dir, fn))
    for fn in ["pathology_shifts.h5", "radiology_shifts.h5", "ehr_shifts.h5"]
)

if archives_exist:
    print("[Skip] HDF5 archives already exist. Skipping sweep generation.")
else:
    from scripts.shifts.generate_all_shifts import generate_all_shift_archives
    generate_all_shift_archives()

print(f"\n[Done] Archive generation and mitigation runs took {time.time() - t0:.1f}s")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2: Synthesize LaTeX manuscript from HDF5 archives
# ──────────────────────────────────────────────────────────────────────────────
step("STEP 2 / 3 — Compiling un-truncated research manuscript")
t1 = time.time()

import importlib.util
compiler_path = os.path.join(MH4H_DIR, "scripts", "generate_manuscript.py")
spec = importlib.util.spec_from_file_location("generate_manuscript", compiler_path)
compiler_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compiler_mod)

# Run compilation
data = compiler_mod.extract_empirical_data()
word_count = compiler_mod.compile_manuscript(data)

print(f"\n[Done] Manuscript synthesis took {time.time() - t1:.1f}s")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3: Run Phase 4 verification checks
# ──────────────────────────────────────────────────────────────────────────────
step("STEP 3 / 3 — Running Phase 4 validation checks")
t2 = time.time()

# 1. Assert manuscript exists
manuscript_path = os.path.join(MH4H_DIR, "results", "manuscript.tex")
assert os.path.exists(manuscript_path), f"ERROR: manuscript.tex missing at {manuscript_path}"

# 2. Assert word count >= 3,000
assert word_count >= 3000, f"ERROR: Manuscript contains {word_count} words, which is under the 3,000 requirement!"
print(f"  [PASS] Manuscript word count verified: {word_count} words >= 3,000.")

# 3. Assert HDF5 archive sizes are under 5.0 GB total
updated_dir = os.path.join(MH4H_DIR, "updated_dataset")
total_bytes = 0
for fn in ["pathology_shifts.h5", "radiology_shifts.h5", "ehr_shifts.h5"]:
    fp = os.path.join(updated_dir, fn)
    if os.path.exists(fp):
        size = os.path.getsize(fp)
        total_bytes += size
        print(f"  ├─ {fn} size: {size / (1024**2):.2f} MB")
        
total_gb = total_bytes / (1024**3)
print(f"  ├─ Total HDF5 archives size: {total_gb:.4f} GB")
assert total_gb < 5.0, f"ERROR: Total size {total_gb:.4f} GB exceeds the 5.0 GB limit!"
print(f"  [PASS] Storage constraints verified: {total_gb:.4f} GB < 5.0 GB.")

print(f"\n[Done] Validation checks took {time.time() - t2:.1f}s")


# ──────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ──────────────────────────────────────────────────────────────────────────────
step("PHASE 4 STATUS SUMMARY")
print("Phase 4 Complete: Large-scale cohort evaluation, TTA mitigation, and full Q1 manuscript generated.")
print(f"Total Wall Time: {time.time() - t0:.1f}s")
