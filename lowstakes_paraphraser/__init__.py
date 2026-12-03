"""Entropy-guided, meaning-preserving low-stakes paraphraser."""

import os

# Auto-enable ROCm gfx1100 override on AMD RDNA3 Phoenix iGPUs (e.g. Radeon 760M)
# before PyTorch initializes HIP; harmless no-op on NVIDIA or CPU-only machines.
if os.path.exists("/dev/kfd"):
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.2")
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")

from .config import ParaphraserConfig
from .paraphraser import LowStakesParaphraser, ParaphraseResult, TokenDecision

__all__ = [
    "ParaphraserConfig",
    "LowStakesParaphraser",
    "ParaphraseResult",
    "TokenDecision",
]
