from PIL import Image

from inspectserve.detector import MemoryBankDetector


def test_detector_scores_normal_image_as_normal() -> None:
    detector = MemoryBankDetector(threshold=0.35)
    normal = Image.new("RGB", (64, 64), color=(210, 210, 210))
    detector.fit([normal])

    result = detector.predict(normal)

    assert result.label == "normal"
    assert result.score < result.threshold


def test_detector_flags_very_different_image() -> None:
    detector = MemoryBankDetector(threshold=0.05)
    normal = Image.new("RGB", (64, 64), color=(210, 210, 210))
    anomaly = Image.new("RGB", (64, 64), color=(0, 0, 0))
    detector.fit([normal])

    result = detector.predict(anomaly)

    assert result.label == "anomaly"
