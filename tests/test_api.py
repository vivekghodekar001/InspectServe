import io

from fastapi.testclient import TestClient
from PIL import Image

from inspectserve.api import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_accepts_image() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color=(210, 210, 210)).save(buffer, format="PNG")
    buffer.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("normal.png", buffer, "image/png")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["label"] in {"normal", "anomaly"}
    assert "score" in payload
