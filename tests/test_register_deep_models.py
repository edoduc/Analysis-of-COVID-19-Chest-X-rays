from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src import register_deep_models as module
from src.config import DEFAULT_CLASSES


def test_check_checkpoint_lineage_accepts_matching_and_legacy_checkpoints():
    module.check_checkpoint_lineage(
        {"split_manifest_md5": "split-1", "classes": DEFAULT_CLASSES}, "model.pt", "split-1"
    )
    module.check_checkpoint_lineage({"epoch": 5}, "legacy.pt", "split-1")
    module.check_checkpoint_lineage([1, 2, 3], "weights.pt", "split-1")


def test_check_checkpoint_lineage_rejects_a_different_split():
    with pytest.raises(ValueError, match="test metrics would be leaked"):
        module.check_checkpoint_lineage(
            {"split_manifest_md5": "old-split"}, "model.pt", "current-split"
        )


def test_check_checkpoint_lineage_rejects_a_different_class_order():
    with pytest.raises(ValueError, match="class order"):
        module.check_checkpoint_lineage(
            {"classes": list(reversed(DEFAULT_CLASSES))}, "model.pt", "split-1"
        )


def test_colab_metrics_keeps_only_convertible_known_metrics():
    checkpoint = {"val_acc": "0.91", "epoch": 8, "train_loss": None, "other": 10}

    assert module.colab_metrics(checkpoint) == {
        "colab_val_acc": 0.91,
        "colab_epoch": 8.0,
    }
    assert module.colab_metrics(None) == {}


def test_get_predictions_loads_cached_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "CACHE_DIR", tmp_path)
    model_cfg = {"name": "resnet50_xray", "checkpoint": tmp_path / "weights.pt", "arch": "resnet50"}
    cached_true = np.array([0, 1, 2])
    cached_pred = np.array([0, 2, 2])
    cache = tmp_path / "preds_resnet50_xray_123456789abc_abcdef012345.npz"
    np.savez(cache, y_true=cached_true, y_pred=cached_pred)
    evaluate = Mock(side_effect=AssertionError("cache should avoid inference"))
    monkeypatch.setattr(module, "evaluate_deep_model", evaluate)

    y_true, y_pred = module.get_predictions(
        model_cfg, "123456789abcdef", "abcdef0123456789", object()
    )

    np.testing.assert_array_equal(y_true, cached_true)
    np.testing.assert_array_equal(y_pred, cached_pred)
    evaluate.assert_not_called()


def test_get_predictions_runs_and_caches_inference(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "CACHE_DIR", tmp_path)
    model_cfg = {"name": "custom_cnn_xray", "checkpoint": tmp_path / "weights.pt", "arch": "custom_cnn"}
    loader = object()
    y_true = np.array([0, 1, 2, 3])
    y_pred = np.array([0, 1, 1, 3])
    evaluate = Mock(return_value=(y_true, y_pred, np.empty((4, 4))))
    monkeypatch.setattr(module, "evaluate_deep_model", evaluate)

    actual_true, actual_pred = module.get_predictions(
        model_cfg, "123456789abcdef", "abcdef0123456789", loader
    )

    np.testing.assert_array_equal(actual_true, y_true)
    np.testing.assert_array_equal(actual_pred, y_pred)
    evaluate.assert_called_once_with(
        model_cfg["checkpoint"],
        arch="custom_cnn",
        img_size=(module.IMG_SIZE, module.IMG_SIZE),
        device_name=module.INFERENCE_DEVICE,
        loader=loader,
        split="test",
    )
    cached = np.load(tmp_path / "preds_custom_cnn_xray_123456789abc_abcdef012345.npz")
    np.testing.assert_array_equal(cached["y_true"], y_true)
    np.testing.assert_array_equal(cached["y_pred"], y_pred)


def test_get_predictions_caches_validation_separately(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "CACHE_DIR", tmp_path)
    model_cfg = {"name": "resnet50_xray", "checkpoint": tmp_path / "weights.pt", "arch": "resnet50"}
    evaluate = Mock(return_value=(np.array([0]), np.array([0]), np.empty((1, 4))))
    monkeypatch.setattr(module, "evaluate_deep_model", evaluate)

    module.get_predictions(model_cfg, "123456789abcdef", "abcdef0123456789", object(), split="validation")

    assert evaluate.call_args.kwargs["split"] == "validation"
    assert (tmp_path / "preds_resnet50_xray_123456789abc_abcdef012345_validation.npz").exists()


def test_register_model_requires_checkpoint(tmp_path):
    model_cfg = {"name": "resnet50_xray", "checkpoint": tmp_path / "missing.pt"}

    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        module.register_model_to_mlflow(model_cfg, object(), "commit", object(), {"split_manifest_md5": "split-1"})


def test_register_model_skips_an_existing_version(tmp_path, monkeypatch):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"weights")
    model_cfg = {"name": "resnet50_xray", "checkpoint": checkpoint}
    existing = SimpleNamespace(version="9")
    read_checkpoint = Mock(side_effect=AssertionError("existing version should skip packaging"))
    monkeypatch.setattr(module, "file_sha256", lambda path: "artifact-sha")
    monkeypatch.setattr(module, "find_version", lambda client, tags: existing)
    monkeypatch.setattr(module, "read_checkpoint", read_checkpoint)
    get_predictions = Mock(side_effect=AssertionError("existing version should skip inference"))
    monkeypatch.setattr(module, "get_predictions", get_predictions)

    module.register_model_to_mlflow(
        model_cfg, object(), "commit", object(), {"split_manifest_md5": "split-1"}
    )

    read_checkpoint.assert_not_called()
    get_predictions.assert_not_called()


def test_register_model_logs_lineage_and_delegates_packaging(tmp_path, monkeypatch):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"weights")
    model_cfg = {
        "name": "resnet50_xray",
        "arch": "resnet50",
        "checkpoint": checkpoint,
        "state_dict_key": None,
        "preprocessing": "grayscale3+imagenet_norm",
        "description": "ResNet test model",
    }
    fingerprint = {"split_manifest_md5": "split-1", "processed_data_md5": "data-1"}
    checkpoint_data = {"split_manifest_md5": "split-1", "val_acc": 0.9}
    predictions = np.arange(len(DEFAULT_CLASSES))
    run = SimpleNamespace(info=SimpleNamespace(run_id="run-1"))
    mlflow_calls = {
        "set_tags": Mock(),
        "log_params": Mock(),
        "log_metrics": Mock(),
        "log_dict": Mock(),
        "log_artifact": Mock(),
    }
    for name, mock in mlflow_calls.items():
        monkeypatch.setattr(module.mlflow, name, mock)
    monkeypatch.setattr(module.mlflow, "start_run", Mock(return_value=nullcontext(run)))
    monkeypatch.setattr(module, "file_sha256", lambda path: "artifact-sha")
    monkeypatch.setattr(module, "find_version", lambda client, tags: None)
    monkeypatch.setattr(module, "read_checkpoint", lambda path: checkpoint_data)
    monkeypatch.setattr(module, "get_predictions", lambda *args, **kwargs: (predictions, predictions))
    monkeypatch.setattr(module, "log_test_dataset", Mock())
    monkeypatch.setattr(
        module, "compute_metrics", lambda *args, prefix="test": {f"{prefix}_accuracy": 1.0}
    )
    monkeypatch.setattr(module, "plot_confusion_matrix", Mock())
    register = Mock(return_value="17")
    monkeypatch.setattr(module, "log_and_register", register)
    client = object()
    loader = object()

    module.register_model_to_mlflow(model_cfg, client, "commit-1", loader, fingerprint)

    tags = mlflow_calls["set_tags"].call_args.args[0]
    assert tags["model_family"] == "resnet50"
    assert tags["split_manifest_md5"] == "split-1"
    assert tags["preprocessing"] == "grayscale3+imagenet_norm"
    logged_metrics = [call.args[0] for call in mlflow_calls["log_metrics"].call_args_list]
    assert {"colab_val_acc": 0.9} in logged_metrics
    assert {"test_accuracy": 1.0} in logged_metrics
    assert {"val_accuracy": 1.0} in logged_metrics
    assert register.call_args.kwargs["expected_test_pred"] is predictions
    assert register.call_args.kwargs["client"] is client


def test_main_requires_mlflow_tracking_uri(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI is not set"):
        module.main([])


def test_model_cfg_for_checkpoint_uses_the_folder_as_architecture(tmp_path):
    ckpt = tmp_path / "resnet50" / "run_42.pt"

    cfg = module.model_cfg_for_checkpoint(ckpt)

    assert cfg["arch"] == "resnet50"
    assert cfg["name"] == "resnet50_run_42"
    assert cfg["checkpoint"] == ckpt.resolve()
    assert cfg["preprocessing"] == "grayscale3+imagenet_norm"


def test_model_cfg_for_checkpoint_prefers_an_explicit_architecture(tmp_path):
    cfg = module.model_cfg_for_checkpoint(tmp_path / "anything" / "w.pt", arch="custom_cnn")

    assert cfg["arch"] == "custom_cnn"
    assert cfg["preprocessing"] == "grayscale3"


def test_model_cfg_for_checkpoint_rejects_an_unknown_architecture(tmp_path):
    with pytest.raises(ValueError, match="Unknown architecture 'vit'"):
        module.model_cfg_for_checkpoint(tmp_path / "vit" / "w.pt")
