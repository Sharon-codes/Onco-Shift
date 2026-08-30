"""
OncoShift Python SDK
Author: Sharon Melhi <sharonmelhi365@gmail.com>

Multi-Modal Health AI Foundation Model Safety & Robustness Auditing Engine.
"""

from .auditor import OncoAuditor
from .math_engine import (
    compute_wasserstein_nd,
    compute_gromov_wasserstein,
    compute_feature_leakage_ratio,
    compute_svcca,
    decompose_brier_score,
    compute_decision_curve,
)
from .shifts import (
    apply_pathology_shift,
    apply_radiology_shift,
    apply_ehr_shift,
)

__version__ = "0.1.1"
__all__ = [
    "OncoAuditor",
    "compute_wasserstein_nd",
    "compute_gromov_wasserstein",
    "compute_feature_leakage_ratio",
    "compute_svcca",
    "decompose_brier_score",
    "compute_decision_curve",
    "apply_pathology_shift",
    "apply_radiology_shift",
    "apply_ehr_shift",
]
