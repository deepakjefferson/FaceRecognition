"""
Embedding utilities leveraging ArcFace via InsightFace.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from utils.detector import Detection, FaceDetector
from utils.helpers import normalize_embedding


class FaceEmbedder:
    """Compute face embeddings given a detector."""

    def __init__(self, detector: Optional[FaceDetector] = None) -> None:
        self.detector = detector or FaceDetector()

    def extract_best_embedding(
        self, frame: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[Detection]]:
        """
        Return the highest-confidence embedding from a frame.

        Returns:
            embedding (np.ndarray or None): 512-dim vector or None if no face found.
            detection (Detection or None): detection metadata for downstream use.
        """
        detections = self.detector.detect_faces(frame)
        if not detections:
            return None, None
        best_face = max(detections, key=lambda det: det.score)
        embedding = normalize_embedding(best_face.embedding)
        return embedding, best_face

    def extract_embeddings(self, frame: np.ndarray) -> Tuple[np.ndarray, Tuple[Detection, ...]]:
        """Return embeddings and corresponding detections for all faces in a frame."""
        detections = self.detector.detect_faces(frame)
        embeddings = [normalize_embedding(det.embedding) for det in detections]
        return np.asarray(embeddings), tuple(detections)


