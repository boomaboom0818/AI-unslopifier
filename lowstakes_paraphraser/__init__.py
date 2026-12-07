"""Entropy-guided, meaning-preserving low-stakes paraphraser."""

import os

# Disable ROCm SDMA by default before PyTorch initializes HIP.
if os.path.exists("/dev/kfd"):
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")

from .config import ParaphraserConfig
from .evasion import DetectorEvasionParaphraser, EvasionConfig, EvasionResult, ParagraphDiagnostic
from .fidelity import (
    FidelityVerdict,
    StrictFidelityVerifier,
    ToneProfile,
    audit_fluency,
    audit_tone_lock,
    extract_tone_profile,
)
from .paraphraser import LowStakesParaphraser, ParaphraseResult, TokenDecision

__all__ = [
    "ParaphraserConfig",
    "LowStakesParaphraser",
    "ParaphraseResult",
    "TokenDecision",
    "DetectorEvasionParaphraser",
    "EvasionConfig",
    "EvasionResult",
    "ParagraphDiagnostic",
    "StrictFidelityVerifier",
    "FidelityVerdict",
    "ToneProfile",
    "extract_tone_profile",
    "audit_tone_lock",
    "audit_fluency",
]
