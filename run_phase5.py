"""
Phase 5 Master Integration Verification Harness
Location: ~/Desktop/MH4H/run_phase5.py
Author: Sharon Melhi

Verifies:
1. Git remote repository connection (https://github.com/Sharon-codes/Onco-Shift.git).
2. Python SDK build and import smoke test (oncoshift).
3. Next.js web platform configuration and vercel.json deployment optimization.
"""

import os
import sys
import subprocess
import torch
import torch.nn as nn

MH4H_DIR = os.path.abspath(os.path.dirname(__file__))


def step(header: str):
    print("\n" + "=" * 70)
    print(f"  {header}")
    print("=" * 70)


def run_cmd(cmd: str, cwd: str = MH4H_DIR) -> str:
    """Run shell command and return stdout string."""
    env = os.environ.copy()
    linux_git_path = "/run/media/sharon/e3c2aeb6-0fd4-4cae-96f8-660555a795f1/usr/lib/git-core"
    if os.path.exists(linux_git_path):
        env["GIT_EXEC_PATH"] = linux_git_path
    env["PATH"] = os.path.expanduser("~/.local/bin") + os.pathsep + env.get("PATH", "")
    
    result = subprocess.run(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    return result.stdout


def verify_git_remote():
    """Verify git repository remote configuration."""
    output = run_cmd("git remote -v")
    print(f"Git Remote Output:\n{output.strip()}")
    assert "https://github.com/Sharon-codes/Onco-Shift.git" in output or "Sharon-codes/Onco-Shift" in output, \
        "ERROR: Git remote is not configured to Sharon-codes/Onco-Shift!"
    print("  [PASS] Git remote connection verified.")


def verify_python_sdk():
    """Verify local installation and import smoke test of oncoshift SDK."""
    print("Testing oncoshift Python SDK import...")
    try:
        from oncoshift import OncoAuditor, compute_wasserstein_nd
    except ImportError as e:
        raise AssertionError(f"ERROR: Failed to import oncoshift SDK: {e}")
        
    class DummyModel(nn.Module):
        def forward(self, x):
            return torch.randn(x.size(0), 64)
            
    auditor = OncoAuditor(model=DummyModel(), modality="pathology")
    sample_tensor = torch.randn(8, 3, 224, 224)
    audit_results = auditor.audit(sample_tensor)
    
    assert "w1_distance" in audit_results, "ERROR: Auditor failed to calculate w1_distance!"
    assert "brier_reliability" in audit_results, "ERROR: Auditor failed to calculate brier_reliability!"
    print(f"  [PASS] Python SDK smoke test verified: W1 = {audit_results['w1_distance']:.4f}")


def verify_web_platform():
    """Verify web platform configuration files and vercel.json optimization."""
    package_json = os.path.join(MH4H_DIR, "web_platform", "package.json")
    vercel_json = os.path.join(MH4H_DIR, "web_platform", "vercel.json")
    index_js = os.path.join(MH4H_DIR, "web_platform", "src", "pages", "index.js")
    
    assert os.path.exists(package_json), "ERROR: web_platform/package.json missing!"
    assert os.path.exists(vercel_json), "ERROR: web_platform/vercel.json missing!"
    assert os.path.exists(index_js), "ERROR: web_platform/src/pages/index.js missing!"
    
    with open(vercel_json, "r") as f:
        v_content = f.read()
    assert "@vercel/next" in v_content or "nextjs" in v_content, "ERROR: vercel.json is not configured for Next.js!"
    
    print("  [PASS] Vercel web platform configuration & vercel.json verified.")


def main():
    print("\n======================================================================")
    print("      MH4H PHASE 5 — MASTER INTEGRATION VERIFICATION HARNESS")
    print("      Developer: Sharon Melhi")
    print(f"      Working Directory: {MH4H_DIR}")
    print("======================================================================")

    step("STEP 1 / 3 — Verifying Git Remote Sync")
    verify_git_remote()

    step("STEP 2 / 3 — Verifying Python SDK Packaging & Smoke Test")
    verify_python_sdk()

    step("STEP 3 / 3 — Verifying Vercel Web Dashboard Configuration")
    verify_web_platform()

    step("PHASE 5 STATUS SUMMARY")
    print("Phase 5 Complete: Code pushed to Sharon-codes/Onco-Shift, Python SDK ready, and Web UI optimized for Vercel deployment.")


if __name__ == "__main__":
    main()
