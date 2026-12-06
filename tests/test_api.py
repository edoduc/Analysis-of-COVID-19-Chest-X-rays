"""
Tests for the model-agnostic FastAPI inference service.
The pyfunc model is faked: the API must only rely on the contract
(bytes in, one probability column per class out).
"""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.config import DEFAULT_CLASSES
from src.serving.registry import signature

FAKE_INFO = {"uri": "models:/covid_xray_classifier@champion", "name": "covid_xray_classifier",
             "version": "7", "alias": "champion", "model_family": "resnet50"}


class FakePyfunc:
    metadata = SimpleNamespace(get_output_schema=lambda: signature().outputs)

    def __init__(self):
        self.calls = 0

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        self.calls += 1
        assert isinstance(df["image"].iloc[0], bytes)
        probs = np.tile([0.1, 0.2, 0.6, 0.1], (len(df), 1))
        return pd.DataFrame(probs, columns=DEFAULT_CLASSES)


@pytest.fixture(scope="module")
def client():
    from src.api.main import app

    with patch("mlflow.pyfunc.load_model", return_value=FakePyfunc()), \
         patch("src.api.main.resolve_version", return_value=FAKE_INFO):
        with TestClient(app) as test_client:
            yield test_client


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.fromarray((np.random.rand(64, 64) * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_root_redirects_to_docs(client: TestClient):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (307, 302, 303)
    assert response.headers["location"] == "/docs"


def test_health_reports_the_served_version(client: TestClient):
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert data["model"]["version"] == "7" and data["model"]["model_family"] == "resnet50"
    assert data["classes"] == list(DEFAULT_CLASSES)
    assert data["mask_at_inference"] is False


def test_predict_success(client: TestClient):
    response = client.post("/predict", files={"file": ("x.png", png_bytes(), "image/png")})
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "Normal" and data["confidence"] == 0.6
    assert set(data["probabilities"]) == set(DEFAULT_CLASSES)
    assert data["model"] == {"name": "covid_xray_classifier", "version": "7"}


def test_predict_corrupt_file(client: TestClient):
    response = client.post("/predict", files={"file": ("corrupt.png", b"invalid_bytes", "image/png")})
    assert response.status_code == 400
    assert "Invalid image" in response.json()["detail"]


def test_predict_empty_file(client: TestClient):
    response = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert response.status_code == 400
    assert "empty" in response.json()["detail"]


def test_predict_too_large(client: TestClient):
    with patch("src.api.main.MAX_UPLOAD_MB", 0.001):
        response = client.post("/predict", files={"file": ("big.png", png_bytes() + b"0" * 2048, "image/png")})
    assert response.status_code == 413
