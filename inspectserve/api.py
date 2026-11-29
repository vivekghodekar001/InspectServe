"""FastAPI service for InspectServe."""

from __future__ import annotations

import io
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .detector import demo_detector

app = FastAPI(title="InspectServe", version="0.1.0")
detector = demo_detector()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": "memory-bank-demo"}


@app.get("/model-info")
def model_info() -> dict[str, object]:
    return {
        "name": "InspectServe memory-bank detector",
        "task": "visual anomaly detection",
        "threshold": detector.threshold,
        "benchmark_context": {
            "source_project": "InspectAI",
            "dataset": "MVTec AD bottle",
            "image_auroc": 0.999206,
            "f1": 0.992126,
            "held_out_test_images": 83,
            "median_cpu_latency_ms": 25.6,
        },
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, object]:
    started = time.perf_counter()
    content = await file.read()
    try:
        image = Image.open(io.BytesIO(content))
        image.load()
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="invalid image file") from exc

    result = detector.predict(image)
    latency_ms = (time.perf_counter() - started) * 1000.0
    return {
        "score": result.score,
        "label": result.label,
        "threshold": result.threshold,
        "latency_ms": round(latency_ms, 3),
    }
