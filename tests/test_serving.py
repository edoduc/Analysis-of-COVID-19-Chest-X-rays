"""
Tests for the pyfunc packaging (src/serving): every model family must take raw
image bytes and return one probability per class, with the training preprocessing.
"""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import LogisticRegression

from src.config import DATA_DIR, DEFAULT_CLASSES, PROJECT_ROOT
from src.models import build_model
from src.preprocessing import load_image_from_path, preprocess_image
from src.serving.pyfunc_models import (
    IMAGE_COLUMN,
    XrayDeepModel,
    XrayFeatureModel,
    decode_grayscale,
    serving_preprocess,
)
from src.serving.registry import signature

DEMO_IMAGES = sorted(p for p in (DATA_DIR / "demo_samples").rglob("*.png") if not p.stem.endswith("_mask"))
@pytest.mark.parametrize("arch", ["custom_cnn", "resnet50", "mobilenet"])
def test_build_model_uses_requested_class_count(arch):
    model = build_model(arch, num_classes=3)
    if arch == "resnet50":
        output_layer = model.fc
    else:
        output_layer = model.classifier[-1]

    assert output_layer.out_features == 3


def test_build_model_rejects_unknown_architecture():
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model("unknown")


@pytest.fixture(scope="module")
def image_bytes() -> list[bytes]:
    assert DEMO_IMAGES, "data/demo_samples has no images"
    return [p.read_bytes() for p in DEMO_IMAGES[:3]]


def save_and_load(tmp_path: Path, python_model, artifacts: dict, model_config: dict):
    path = tmp_path / "model"
    mlflow.pyfunc.save_model(
        path,
        python_model=python_model,
        artifacts=artifacts,
        model_config=model_config,
        code_paths=[str(PROJECT_ROOT / "src")],
        signature=signature(),
    )
    return mlflow.pyfunc.load_model(str(path))


def check_output(out: pd.DataFrame, n: int) -> None:
    assert list(out.columns) == list(DEFAULT_CLASSES)
    assert len(out) == n
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)


def test_decode_rejects_garbage_and_accepts_base64(image_bytes):
    with pytest.raises(ValueError):
        decode_grayscale(b"not an image")
    with pytest.raises(ValueError):
        decode_grayscale(b"")
    raw = decode_grayscale(image_bytes[0])
    assert raw.ndim == 2 and raw.dtype == np.uint8
    assert np.array_equal(decode_grayscale(base64.b64encode(image_bytes[0]).decode()), raw)


def test_serving_preprocess_matches_dataset_preprocessing():
    """Same steps as preprocess_dataset (minus the mask), down to the saved uint8."""
    path = DEMO_IMAGES[0]
    expected = np.clip(preprocess_image(load_image_from_path(path), mask=None), 0, 255).astype(np.uint8)
    got = serving_preprocess(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
    assert got.shape == (299, 299) and got.dtype == np.uint8
    assert np.array_equal(got, expected)


def test_deep_model_contract(tmp_path, image_bytes):
    torch.manual_seed(0)
    weights = tmp_path / "weights.pt"
    torch.save({"model_state_dict": build_model("custom_cnn", len(DEFAULT_CLASSES)).state_dict()}, weights)
    cfg = {"arch": "custom_cnn", "img_size": [224, 224], "classes": list(DEFAULT_CLASSES),
           "state_dict_key": "model_state_dict"}
    model = save_and_load(tmp_path, XrayDeepModel(), {"weights": str(weights)}, cfg)

    out = model.predict(pd.DataFrame({IMAGE_COLUMN: image_bytes}))
    check_output(out, len(image_bytes))

    processed = [serving_preprocess(decode_grayscale(b)) for b in image_bytes]
    assert np.allclose(model.unwrap_python_model().predict_processed(processed), out.to_numpy(), atol=1e-6)


def test_feature_model_contract(tmp_path, image_bytes):
    rng = np.random.default_rng(0)
    pipeline = LogisticRegression(max_iter=200).fit(rng.normal(size=(40, 15)), np.arange(40) % 4)
    joblib.dump(pipeline, tmp_path / "pipeline.joblib")
    cfg = {"features": ["stats"], "lbp": {"radius": 3, "method": "uniform"},
           "hog": {"hog_image_size": [160, 160]}, "classes": list(DEFAULT_CLASSES)}
    model = save_and_load(tmp_path, XrayFeatureModel(), {"pipeline": str(tmp_path / "pipeline.joblib")}, cfg)

    out = model.predict(pd.DataFrame({IMAGE_COLUMN: image_bytes}))
    check_output(out, len(image_bytes))
