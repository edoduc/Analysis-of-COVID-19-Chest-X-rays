"""
COVID-19 chest X-ray inference API.

Model-agnostic: it loads whatever MLflow pyfunc MODEL_URI points to (by default
the '@champion' version of 'covid_xray_classifier') and sends it the raw image
bytes. Each registered version embeds its own preprocessing (src/serving), so
switching model = moving the alias + restarting the API. No code change.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
import mlflow
import mlflow.pyfunc
import pandas as pd
from pydantic import BaseModel

from src.serving.pyfunc_models import IMAGE_COLUMN, decode_grayscale
from src.serving.registry import REGISTERED_MODEL

load_dotenv()

MODEL_URI = os.getenv("MODEL_URI", f"models:/{REGISTERED_MODEL}@champion")
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
LINEAGE_TAGS = ("model_family", "features", "split_manifest_md5", "contract_version")

state: dict[str, Any] = {}


def resolve_version(uri: str) -> dict[str, Any]:
    """Name / version / lineage tags behind a 'models:/name@alias' or 'models:/name/version' URI."""
    if not uri.startswith("models:/"):
        return {"uri": uri}
    ref = uri.removeprefix("models:/")
    client = mlflow.MlflowClient()
    if "@" in ref:
        name, alias = ref.split("@", 1)
        mv = client.get_model_version_by_alias(name, alias)
    else:
        name, _, version = ref.partition("/")
        alias = None
        mv = client.get_model_version(name, version)
    return {
        "uri": uri,
        "name": name,
        "version": str(mv.version),
        "alias": alias,
        "run_id": mv.run_id,
        **{k: mv.tags[k] for k in LINEAGE_TAGS if k in mv.tags},
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail at startup, not on the first request, if the model can't be loaded.
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.pyfunc.load_model(MODEL_URI)
    schema = model.metadata.get_output_schema()
    if schema is None:
        raise RuntimeError(f"{MODEL_URI} has no output schema: it is not a covid_xray_classifier pyfunc.")
    state["model"] = model
    state["classes"] = schema.input_names()
    state["info"] = resolve_version(MODEL_URI)
    yield
    state.clear()


app = FastAPI(title="COVID-19 Chest X-Ray Inference API", lifespan=lifespan)


class ModelRef(BaseModel):
    name: str | None = None
    version: str | None = None


class Prediction(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    model: ModelRef


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": state["info"],
        "classes": state["classes"],
        "mask_at_inference": False,
    }


@app.post("/predict", response_model=Prediction)
def predict(file: UploadFile = File(...)):
    max_bytes = int(MAX_UPLOAD_MB * 1024 * 1024)
    content = file.file.read(max_bytes + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File larger than {MAX_UPLOAD_MB:g} MB.")
    try:
        decode_grayscale(content)  # reject non-images with a clear 400 before calling the model
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    probs = state["model"].predict(pd.DataFrame({IMAGE_COLUMN: [content]})).iloc[0]
    probabilities = {c: round(float(probs[c]), 4) for c in state["classes"]}
    top = max(probabilities, key=probabilities.get)
    return Prediction(
        prediction=top,
        confidence=probabilities[top],
        probabilities=probabilities,
        model=ModelRef(name=state["info"].get("name"), version=state["info"].get("version")),
    )
