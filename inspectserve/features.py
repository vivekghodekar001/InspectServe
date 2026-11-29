"""Compact image features for anomaly detection."""

from __future__ import annotations

import numpy as np
from PIL import Image


def extract_features(image: Image.Image, size: int = 32) -> np.ndarray:
    """Return a normalized feature vector for an inspection image.

    The vector combines downscaled grayscale structure with color histograms.
    It is intentionally lightweight so the demo service runs on CPU without a
    large model download.
    """

    rgb = image.convert("RGB").resize((size, size))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)

    # Local contrast summary from image gradients.
    grad_x = np.abs(np.diff(gray, axis=1)).mean()
    grad_y = np.abs(np.diff(gray, axis=0)).mean()

    histograms: list[np.ndarray] = []
    for channel in range(3):
        hist, _ = np.histogram(arr[:, :, channel], bins=16, range=(0.0, 1.0))
        histograms.append(hist.astype(np.float32) / max(float(hist.sum()), 1.0))

    features = np.concatenate(
        [
            gray.reshape(-1),
            np.concatenate(histograms),
            np.array([grad_x, grad_y, gray.mean(), gray.std()], dtype=np.float32),
        ]
    ).astype(np.float32)

    norm = float(np.linalg.norm(features))
    if norm > 0:
        features = features / norm
    return features
