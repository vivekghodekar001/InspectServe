"""Memory-bank anomaly detector."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .features import extract_features


@dataclass
class Prediction:
    score: float
    label: str
    threshold: float


class MemoryBankDetector:
    """Nearest-neighbor anomaly detector over normal image features."""

    def __init__(self, threshold: float = 0.35) -> None:
        self.threshold = threshold
        self.memory: np.ndarray | None = None

    def fit(self, images: list[Image.Image]) -> None:
        if not images:
            raise ValueError("at least one normal image is required")
        self.memory = np.stack([extract_features(image) for image in images])

    def predict(self, image: Image.Image) -> Prediction:
        if self.memory is None:
            raise RuntimeError("detector has not been fitted")
        feature = extract_features(image)
        distances = np.linalg.norm(self.memory - feature, axis=1)
        score = float(np.min(distances))
        label = "anomaly" if score >= self.threshold else "normal"
        return Prediction(score=score, label=label, threshold=self.threshold)


def demo_detector() -> MemoryBankDetector:
    """Create a tiny fitted detector for demos and tests."""

    detector = MemoryBankDetector(threshold=0.35)
    normal = Image.new("RGB", (64, 64), color=(210, 210, 210))
    detector.fit([normal])
    return detector
