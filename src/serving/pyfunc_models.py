"""
MLflow pyfunc wrappers: each registered model is the WHOLE inference chain.

Contract (identical for every model family):
  input  -> DataFrame with one binary column "image" holding raw image file bytes
  output -> DataFrame with one column per class, holding probabilities

Inside: decode -> the project's preprocessing (no lung mask) -> the model's own
transform or feature extraction -> the model. The API only sends bytes.
"""

from __future__ import annotations

import base64
from typing import Any, Sequence

import cv2
import mlflow.pyfunc
import numpy as np
import pandas as pd

from src.preprocessing import preprocess_image

# Bump when the input/output contract or the preprocessing chain changes:
# it is part of the registration idempotency key.
CONTRACT_VERSION = "1"
IMAGE_COLUMN = "image"
SERVING_IMAGE_SIZE = 299  # resolution of data/processed


def decode_grayscale(data: bytes | str) -> np.ndarray:
    """Raw file bytes (or their base64 string, as sent by `mlflow models serve`) -> grayscale uint8."""
    if isinstance(data, str):
        data = base64.b64decode(data)
    buffer = np.frombuffer(bytes(data), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE) if buffer.size else None
    if image is None:
        raise ValueError("The input is not a readable image.")
    return image


def serving_preprocess(image: np.ndarray, size: int = SERVING_IMAGE_SIZE) -> np.ndarray:
    """
    Same steps as `preprocess_dataset` (src/preprocessing.py) when it built
    data/processed, except the lung mask, which is not available at inference.
    """
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    processed = preprocess_image(resized, mask=None, target_size=size)
    return np.clip(processed, 0, 255).astype(np.uint8)


def inference_device() -> str:
    """XRAY_DEVICE=cpu|cuda forces a device; by default the GPU is used if there is one."""
    import os

    import torch

    wanted = os.getenv("XRAY_DEVICE", "").strip().lower()
    if wanted:
        return wanted
    return "cuda" if torch.cuda.is_available() else "cpu"


def _image_bytes(model_input: Any) -> list:
    if isinstance(model_input, pd.DataFrame):
        if IMAGE_COLUMN not in model_input.columns:
            raise ValueError(f"Input must have an '{IMAGE_COLUMN}' column with the image file bytes.")
        return list(model_input[IMAGE_COLUMN])
    if isinstance(model_input, (bytes, bytearray, str)):
        return [model_input]
    return list(model_input)


class XrayModel(mlflow.pyfunc.PythonModel):
    """Common part: raw bytes in, one probability per class out."""

    classes: list[str]

    def predict(self, context, model_input, params=None):
        images = [serving_preprocess(decode_grayscale(b)) for b in _image_bytes(model_input)]
        return pd.DataFrame(self.predict_processed(images), columns=self.classes)

    def predict_processed(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Probabilities for images already preprocessed like data/processed (uint8, 299x299)."""
        raise NotImplementedError


class XrayDeepModel(XrayModel):
    """
    PyTorch model. artifacts: {"weights": checkpoint file}.
    model_config: arch, img_size, classes, state_dict_key (optional), batch_size (optional).
    """

    def load_context(self, context):
        import torch

        from src.models import build_model
        from src.models.checkpoint import load_weights
        from src.models.transforms import eval_transform_for

        cfg = context.model_config
        self.classes = list(cfg["classes"])
        self.batch_size = int(cfg.get("batch_size", 32))
        self.transform = eval_transform_for(cfg["arch"], cfg["img_size"])
        self.device = torch.device(inference_device())
        net = build_model(cfg["arch"], num_classes=len(self.classes))
        self.net = load_weights(net, context.artifacts["weights"], cfg.get("state_dict_key")).to(self.device)

    def predict_processed(self, images: Sequence[np.ndarray]) -> np.ndarray:
        import torch
        from PIL import Image

        out = []
        with torch.no_grad():
            for i in range(0, len(images), self.batch_size):
                batch = torch.stack(
                    [self.transform(Image.fromarray(img)) for img in images[i : i + self.batch_size]]
                )
                out.append(torch.softmax(self.net(batch.to(self.device)), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, len(self.classes)))


class XrayFeatureModel(XrayModel):
    """
    Classical ML pipeline on handcrafted features. artifacts: {"pipeline": .joblib file}.
    model_config: features (ordered, e.g. ["stats", "hog"]), lbp, hog, classes.
    """

    def load_context(self, context):
        import joblib

        cfg = context.model_config
        self.classes = list(cfg["classes"])
        self.features = list(cfg["features"])
        self.lbp_config = dict(cfg["lbp"])
        self.hog_config = dict(cfg["hog"])
        self.pipeline = joblib.load(context.artifacts["pipeline"])
        if list(self.pipeline.classes_) != list(range(len(self.classes))):
            raise ValueError(f"Pipeline labels {self.pipeline.classes_} do not match {self.classes}")

    def predict_processed(self, images: Sequence[np.ndarray]) -> np.ndarray:
        from src.feature_extraction_ml import extract_features_from_images

        if len(images) == 0:
            return np.empty((0, len(self.classes)))
        stats, lbp, hog = extract_features_from_images(
            images, "serving", self.lbp_config, self.hog_config, show_progress=False
        )
        by_name = {"stats": stats, "lbp": lbp, "hog": hog}
        x = np.hstack([by_name[f] for f in self.features])  # same order as train_ml
        return self.pipeline.predict_proba(x)
