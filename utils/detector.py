"""
Face detection utilities built on top of InsightFace RetinaFace.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from config import DETECTION_SIZE, INSIGHTFACE_MODEL_NAME, MIN_FACE_SCORE
from utils.helpers import select_execution_providers


@dataclass
class Detection:
    """Container for face detection results."""

    bbox: np.ndarray
    score: float
    embedding: np.ndarray
    kps: np.ndarray

    @property
    def rect(self) -> tuple[int, int, int, int]:
        """Return bounding box coordinates as integers."""
        x1, y1, x2, y2 = self.bbox.astype(int)
        return int(x1), int(y1), int(x2), int(y2)


class FaceDetector:
    """Wrapper around InsightFace RetinaFace + ArcFace pipeline."""

    def __init__(self) -> None:
        providers = select_execution_providers()
        self.app = FaceAnalysis(name=INSIGHTFACE_MODEL_NAME, providers=providers)
        # ctx_id=-1 selects CPU; ctx_id=0 selects first GPU provider when available.
        ctx_id = 0 if "CUDAExecutionProvider" in providers else -1
        self.app.prepare(ctx_id=ctx_id, det_size=DETECTION_SIZE)

    def detect_faces(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect faces in a BGR frame.

        Returns a list of Detection objects filtered by minimum confidence score.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = self.app.get(rgb_frame)
        detections: List[Detection] = []
        for face in faces:
            if face.det_score < MIN_FACE_SCORE:
                continue
            detections.append(
                Detection(
                    bbox=face.bbox.copy(),
                    score=float(face.det_score),
                    embedding=face.normed_embedding.copy(),
                    kps=face.kps.copy(),
                )
            )
        return detections


