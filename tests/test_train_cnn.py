from argparse import Namespace

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from src import train_cnn as module
from src.config import DEFAULT_CLASSES
from src.models.checkpoint import load_weights, read_checkpoint


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(3 * 8 * 8, len(DEFAULT_CLASSES))

    def forward(self, inputs):
        return self.classifier(inputs.flatten(start_dim=1))


class TinyDatasetLoader:
    def __init__(self, processed_dir):
        self.processed_dir = processed_dir
        self.dataset = TensorDataset(
            torch.randn(8, 3, 8, 8),
            torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
        )

    def fingerprint(self):
        return {
            "split_manifest_md5": "split-md5",
            "processed_data_md5": "processed-md5",
        }

    def torch_dataset(self, _split, transform=None):
        del transform
        return self.dataset

    def split_frame(self, _split):
        return pd.DataFrame(
            {
                "class_name": DEFAULT_CLASSES,
                "image_path": [f"{name}/image.png" for name in DEFAULT_CLASSES],
            }
        )


def test_select_device_auto_and_explicit_cuda(monkeypatch):
    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: False)
    assert module.select_device("auto") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        module.select_device("cuda")

    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: True)
    assert module.select_device("auto") == torch.device("cuda")


def test_train_transform_matches_resnet_input_contract():
    from PIL import Image

    transformed = module.build_train_transform()(Image.new("L", (32, 32)))

    assert transformed.shape == (3, module.DEFAULT_IMAGE_SIZE, module.DEFAULT_IMAGE_SIZE)
    assert transformed.dtype == torch.float32


def test_train_tracks_validation_and_saves_compatible_no_mask_checkpoint(
    tmp_path, monkeypatch
):
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    args = Namespace(
        processed_dir=tmp_path / "processed_no_mask",
        output_dir=tmp_path / "models" / "resnet50",
        tracking_uri=tracking_uri,
        experiment_name="train-cnn-test",
        device="cpu",
        image_size=module.DEFAULT_IMAGE_SIZE,
        batch_size=4,
        epochs=1,
        learning_rate=module.DEFAULT_LEARNING_RATE,
        weight_decay=module.DEFAULT_WEIGHT_DECAY,
        patience=1,
        seed=module.DEFAULT_SEED,
        num_workers=0,
    )
    monkeypatch.setattr(module, "DatasetLoader", TinyDatasetLoader)
    monkeypatch.setattr(module, "build_pretrained_model", lambda num_classes: TinyModel())
    monkeypatch.setattr(
        module,
        "evaluate_deep_model",
        lambda *args, **kwargs: (
            np.array([0, 1, 2, 3]),
            np.array([0, 1, 2, 3]),
            np.empty((4, len(DEFAULT_CLASSES))),
        ),
    )

    checkpoint_path = module.train(args)

    assert checkpoint_path.name == "resnet50_no_mask_best.pth"
    checkpoint = read_checkpoint(checkpoint_path)
    assert checkpoint["split_manifest_md5"] == "split-md5"
    assert checkpoint["classes"] == DEFAULT_CLASSES
    assert checkpoint["data_variant"] == "no_mask"
    restored_model = load_weights(TinyModel(), checkpoint_path)
    assert restored_model.training is False

    mlflow.set_tracking_uri(args.tracking_uri)
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(args.experiment_name)
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.params["optimizer"] == "AdamW"
    assert run.data.params["scheduler"] == "ReduceLROnPlateau"
    assert run.data.params["device"] == "cpu"
    assert run.data.tags["data_variant"] == "no_mask"
    assert run.data.metrics["val_f1_macro"] >= 0
    assert run.data.metrics["test_f1_macro"] == 1.0
    artifacts = client.list_artifacts(run.info.run_id, "checkpoints")
    assert [artifact.path for artifact in artifacts] == [
        "checkpoints/resnet50_no_mask_best.pth"
    ]