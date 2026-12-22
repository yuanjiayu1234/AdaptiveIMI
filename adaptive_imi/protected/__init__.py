"""Integrity metadata and runtime guards for the protected AdaptiveIMI implementation."""

from .integrity import (
    ALLOW_MODIFIED_ENV,
    IntegrityReport,
    reject_protected_overrides,
    reset_integrity_cache,
    seal_protected_class,
    verify_protected_integrity,
    verify_runtime_methods,
)

__all__ = [
    "ALLOW_MODIFIED_ENV",
    "IntegrityReport",
    "reject_protected_overrides",
    "reset_integrity_cache",
    "seal_protected_class",
    "verify_protected_integrity",
    "verify_runtime_methods",
]
