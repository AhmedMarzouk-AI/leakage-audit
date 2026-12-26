"""leakage_audit: find the features and split mistakes that inflate a model's score."""

from .audit import audit_frame, AuditReport
from .detectors import (
    check_duplicates,
    check_near_duplicates,
    check_group_overlap,
    check_temporal,
    check_univariate,
    check_shift,
)
from .model import LogisticModel, auc, encode

__all__ = [
    "audit_frame",
    "AuditReport",
    "check_duplicates",
    "check_near_duplicates",
    "check_group_overlap",
    "check_temporal",
    "check_univariate",
    "check_shift",
    "LogisticModel",
    "auc",
    "encode",
]
__version__ = "0.1.0"
