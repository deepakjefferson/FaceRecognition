"""
Cosine-similarity based face matcher.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from config import SIMILARITY_THRESHOLD
from utils.helpers import cosine_similarity, normalize_embedding


@dataclass
class MatchResult:
    """Represents the outcome of comparing one embedding against known faces."""

    name: Optional[str]
    similarity: float

    @property
    def confidence_percent(self) -> float:
        """Convert similarity into a human-readable percentage."""
        return max(0.0, min(1.0, self.similarity)) * 100.0

    @property
    def is_match(self) -> bool:
        """Return True if the result meets the configured similarity threshold."""
        return self.name is not None


class FaceMatcher:
    """Compare embeddings against stored identities."""

    def __init__(self, embeddings: Dict[str, np.ndarray], threshold: float = SIMILARITY_THRESHOLD) -> None:
        self.threshold = threshold
        self.embeddings = {name: normalize_embedding(vec) for name, vec in embeddings.items()}

    def match(self, probe: np.ndarray) -> MatchResult:
        """Return the best match for the probe embedding."""
        if not self.embeddings:
            return MatchResult(name=None, similarity=0.0)

        probe = normalize_embedding(probe)

        best_name: Optional[str] = None
        best_similarity = float("-inf")
        for name, stored_vec in self.embeddings.items():
            similarity = cosine_similarity(probe, stored_vec)
            if similarity > best_similarity:
                best_similarity = similarity
                best_name = name

        if best_similarity >= self.threshold:
            return MatchResult(name=best_name, similarity=best_similarity)
        return MatchResult(name=None, similarity=best_similarity)

    def update_embeddings(self, embeddings: Dict[str, np.ndarray]) -> None:
        """Update matcher with a new embeddings dictionary."""
        self.embeddings = {name: normalize_embedding(vec) for name, vec in embeddings.items()}


