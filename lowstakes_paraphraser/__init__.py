"""Entropy-guided, meaning-preserving low-stakes paraphraser."""

import os

# Disable ROCm SDMA by default before PyTorch initializes HIP.
if os.path.exists("/dev/kfd"):
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")

from .config import ParaphraserConfig
from .paraphraser import LowStakesParaphraser, ParaphraseResult, TokenDecision

__all__ = [
    "ParaphraserConfig",
    "LowStakesParaphraser",
    "ParaphraseResult",
    "TokenDecision",
]
