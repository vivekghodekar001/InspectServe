# InspectServe

Production-style visual anomaly detection service that packages an InspectAI-style memory-bank detector behind a FastAPI API.

InspectServe is a showcase project for ML systems + computer vision: it combines reproducible anomaly scoring, API serving, Docker packaging, tests, CI, and honest benchmark reporting.

## What it does

- Extracts compact image features from inspection images.
- Builds a normal-image memory bank.
- Scores new images by nearest-neighbor distance to normal examples.
- Serves predictions through FastAPI with health, model-info, and predict endpoints.
- Ships with Docker, tests, and a GitHub Actions CI workflow.

## Prior benchmark context

The related InspectAI project reports MVTec AD bottle results of image AUROC 0.999206, F1 0.992126, 83 held-out test images, and 25.6 ms median CPU inference. InspectServe packages the serving layer around that detector family; reproduce benchmarks with your own dataset/model artifacts before quoting deployment metrics.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn inspectserve.api:app --reload
```

Open `http://127.0.0.1:8000/docs` for the API UI.

## API

- `GET /health` — service health and model status
- `GET /model-info` — detector configuration and benchmark context
- `POST /predict` — multipart image upload; returns anomaly score, label, threshold, and latency

## Project structure

```text
inspectserve/
├── inspectserve/
│   ├── api.py
│   ├── detector.py
│   └── features.py
├── tests/
│   ├── test_detector.py
│   └── test_api.py
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml
```

## Limitations

- The bundled detector is a lightweight baseline for demonstration and API packaging.
- Production use requires dataset-specific training, calibration, threshold selection, and validation on representative camera data.
- Benchmark numbers must be reproduced for each category, camera setup, and deployment environment.

## License

MIT
