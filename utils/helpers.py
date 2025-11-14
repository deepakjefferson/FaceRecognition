"""
Utility helpers shared across the face recognition project.
"""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Iterator, Tuple

import cv2
import numpy as np

from config import DATASET_DIR, EMBEDDINGS_PATH


def timestamped_print(message: str) -> None:
    """Print a message prefixed with the current time."""
    now = datetime.now().strftime("%H:%M:%S")
    print(f"[{now}] {message}")


def ensure_directory(path: Path) -> None:
    """Create a directory (and parents) if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)


def iter_person_directories(dataset_dir: Path = DATASET_DIR) -> Iterator[Tuple[str, Path]]:
    """Yield (person_name, directory) pairs for every person in the dataset."""
    for person_dir in sorted(dataset_dir.iterdir()):
        if person_dir.is_dir():
            yield person_dir.name, person_dir


def iter_image_paths(person_dir: Path) -> Iterator[Path]:
    """Yield valid image paths for a given person's directory."""
    allowed_suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    for image_path in sorted(person_dir.iterdir()):
        if image_path.is_file() and image_path.suffix.lower() in allowed_suffixes:
            yield image_path


def load_image(image_path: Path) -> np.ndarray | None:
    """Load an image using OpenCV and return as BGR array."""
    image = cv2.imread(str(image_path))
    if image is None:
        timestamped_print(f"Warning: Unable to read image {image_path}")
    return image


def save_embeddings(embeddings: Dict[str, np.ndarray], path: Path = EMBEDDINGS_PATH) -> None:
    """Persist embeddings to disk as a pickle file."""
    ensure_directory(path.parent)
    with path.open("wb") as handle:
        pickle.dump(embeddings, handle)


def load_embeddings(path: Path = EMBEDDINGS_PATH) -> Dict[str, np.ndarray]:
    """Load embeddings dictionary from disk. Returns an empty dict if missing."""
    if not path.exists():
        timestamped_print(f"Warning: Embeddings file not found at {path}.")
        return {}
    with path.open("rb") as handle:
        data = pickle.load(handle)
    # Ensure numpy arrays for downstream cosine similarity calculations.
    return {name: np.asarray(vector, dtype=np.float32) for name, vector in data.items()}


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """L2-normalize an embedding vector to unit length."""
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return embedding
    return embedding / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def select_execution_providers() -> Iterable[str]:
    """
    Select ONNX Runtime execution providers.

    Attempts to prefer CUDA if available, otherwise falls back to CPU execution.
    """
    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            return ("CUDAExecutionProvider", "CPUExecutionProvider")
    except Exception:  # pragma: no cover - best-effort detection
        pass
    return ("CPUExecutionProvider",)


