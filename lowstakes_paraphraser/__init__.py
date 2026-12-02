"""Entropy-guided, meaning-preserving low-stakes paraphraser."""

from .config import ParaphraserConfig
from .paraphraser import LowStakesParaphraser, ParaphraseResult, TokenDecision

__all__ = [
    "ParaphraserConfig",
    "LowStakesParaphraser",
    "ParaphraseResult",
    "TokenDecision",
]
