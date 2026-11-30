<table align="center"><tr><td><img src="assets/logo.webp" alt="InspectServe logo" width="96"></td><td>

# InspectServe

**Upload normal images. Score any new image for anomalies.**

</td></tr></table>

<p align="center">
  <img src="https://github.com/vivekghodekar001/InspectServe/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://inspectserve.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://inspectserve.vercel.app">https://inspectserve.vercel.app</a></p>

## Overview

InspectServe is a production-style visual anomaly detection service: a memory-bank detector behind a FastAPI API, with an input-first web demo. Upload photos of good products to build the memory bank, then score any new image — the browser scorer runs the identical feature extraction and nearest-neighbor scoring as the Python service (verified to match to 6 decimal places), and the same scoring is available through `POST /predict`.

## Highlights

- Input-first demo: your normal images build the bank, your test image gets the score
- Memory-bank nearest-neighbor detection over 1,076-dim image features (grayscale structure + color histograms + gradient summaries)
- FastAPI service with `GET /health`, `GET /model-info`, `POST /predict`
- Browser and API scorers verified numerically identical on the same pixels
- Docker packaging, tests, and GitHub Actions CI

## Architecture

```mermaid
flowchart LR
  A[Normal images] --> B[Feature extraction]
  B --> C[Memory bank]
  D[Test image] --> E[Feature extraction]
  E --> F[Nearest-neighbor distance]
  C --> F
  F --> G{Score >= threshold?}
  G -->|yes| H[Anomaly]
  G -->|no| I[Normal]
```

## Benchmark context

The related InspectAI project reports MVTec AD bottle results of image AUROC 0.999206, F1 0.992126, 83 held-out test images, and 25.6 ms median CPU inference. InspectServe packages the serving layer around that detector family; reproduce benchmarks with your own dataset and camera setup before quoting deployment metrics.

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/InspectServe.git
cd InspectServe
pip install -r requirements.txt pytest
python -m pytest -q
uvicorn inspectserve.api:app --reload
```

Open `http://127.0.0.1:8000/docs` for the API UI, or use the live demo.

## Usage

```bash
curl -X POST https://inspectserve.vercel.app/predict -F "file=@your-image.jpg"
# {"score": 0.4123, "label": "anomaly", "threshold": 0.35, "latency_ms": 18.2}
```

```python
from inspectserve.detector import MemoryBankDetector
from PIL import Image

detector = MemoryBankDetector(threshold=0.35)
detector.fit([Image.open("normal1.jpg"), Image.open("normal2.jpg")])
print(detector.predict(Image.open("test.jpg")))
```

## Project structure

```text
InspectServe/
├── inspectserve/
│   ├── api.py          # FastAPI app (/health, /model-info, /predict)
│   ├── detector.py     # memory-bank nearest-neighbor detector
│   └── features.py     # 1,076-dim image feature extraction
├── api/index.py        # Vercel serverless entry
├── index.html          # input-first live demo
├── tests/              # detector + API tests
└── Dockerfile
```

## Limitations

- The bundled feature extractor is a lightweight CPU baseline for demonstration and API packaging.
- Production use requires dataset-specific training, calibration, threshold selection, and validation on representative camera data.
- Browser scoring resizes images with canvas; API scoring resizes with Pillow, so scores on large images can differ slightly.

## License

MIT
