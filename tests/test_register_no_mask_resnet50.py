from argparse import Namespace
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src import register_no_mask_resnet50 as module
from src.config import DEFAULT_CLASSES


def valid_checkpoint(split_md5="split-1"):
    return {
        "model_state_dict": {"weight": object()},
        "data_variant": "no_mask",
        "split_manifest_md5": split_md5,
        "classes": list(DEFAULT_CLASSES),
        "img_size": 224,
    }


def test_validate_checkpoint_requires_matching_no_mask_lineage():
    fingerprint = {"split_manifest_md5": "split-1"}

    assert module.validate_checkpoint(valid_checkpoint(), fingerprint)["img_size"] == 224
    with pytest.raises(ValueError, match="split_manifest_md5"):
        module.validate_checkpoint(valid_checkpoint("other-split"), fingerprint)
    with pytest.raises(ValueError, match="no-mask"):
        checkpoint = valid_checkpoint()
        checkpoint["data_variant"] = "masked"
        module.validate_checkpoint(checkpoint, fingerprint)


def test_register_packages_and_registers_checkpoint(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "resnet50_no_mask_best.pth"
    checkpoint_path.write_bytes(b"checkpoint")
    args = Namespace(
        checkpoint=checkpoint_path,
        processed_dir=tmp_path / "processed_no_mask",
        tracking_uri="http://tracking.test",
        experiment_name="XRay_NoMask_ML",
        batch_size=16,
        device="cpu",
        run_name="register-test",
    )
    fingerprint = {
        "split_manifest_md5": "split-1",
        "processed_data_md5": "processed-1",
    }
    loader = SimpleNamespace(
        fingerprint=Mock(return_value=fingerprint),
    )
    client = object()
    monkeypatch.setattr(module, "DatasetLoader", lambda processed_dir: loader)
    monkeypatch.setattr(module, "read_checkpoint", lambda path: valid_checkpoint())
    monkeypatch.setattr(module, "file_sha256", lambda path: "checkpoint-sha")
    monkeypatch.setattr(module, "find_version", lambda client, tags: None)
    monkeypatch.setattr(module.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(module.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(module.mlflow, "set_experiment", Mock())
    monkeypatch.setattr(module.mlflow, "start_run", Mock(return_value=nullcontext()))
    monkeypatch.setattr(module.mlflow, "set_tags", Mock())
    monkeypatch.setattr(module.mlflow, "log_params", Mock())
    monkeypatch.setattr(module.mlflow, "log_metrics", Mock())
    monkeypatch.setattr(module, "log_test_dataset", Mock())
    y_true = np.array([0, 1, 2, 3])
    y_pred = np.array([0, 1, 2, 3])
    evaluate = Mock(return_value=(y_true, y_pred, np.empty((4, 4))))
    monkeypatch.setattr(module, "evaluate_deep_model", evaluate)
    register_model = Mock(return_value="31")
    monkeypatch.setattr(module, "log_and_register", register_model)

    version = module.register(args)

    assert version == "31"
    common = dict(arch="resnet50", img_size=(224, 224), batch_size=16, device_name="cpu", loader=loader)
    assert [c.kwargs.get("split", "test") for c in evaluate.call_args_list] == ["test", "validation"]
    for call in evaluate.call_args_list:
        assert call.args == (checkpoint_path,)
        assert {k: call.kwargs[k] for k in common} == common
    logged = [c.args[0] for c in module.mlflow.log_metrics.call_args_list]
    assert any("val_f1_macro" in m for m in logged)
    assert any("test_f1_macro" in m for m in logged)
    register_kwargs = register_model.call_args.kwargs
    assert register_kwargs["expected_test_pred"] is y_pred
    assert register_kwargs["model_config"]["state_dict_key"] == "model_state_dict"
    assert register_kwargs["lineage_tags"]["data_variant"] == "no_mask"
    assert register_kwargs["client"] is client


def test_register_skips_version_when_checkpoint_is_already_registered(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "resnet50_no_mask_best.pth"
    checkpoint_path.write_bytes(b"checkpoint")
    args = Namespace(
        checkpoint=checkpoint_path,
        processed_dir=tmp_path / "processed_no_mask",
        tracking_uri="http://tracking.test",
        experiment_name="XRay_NoMask_ML",
        batch_size=16,
        device="auto",
        run_name="register-test",
    )
    fingerprint = {"split_manifest_md5": "split-1", "processed_data_md5": "processed-1"}
    loader = SimpleNamespace(fingerprint=Mock(return_value=fingerprint))
    existing = SimpleNamespace(version="30")
    evaluate = Mock(side_effect=AssertionError("existing version should skip evaluation"))
    monkeypatch.setattr(module, "DatasetLoader", lambda processed_dir: loader)
    monkeypatch.setattr(module, "read_checkpoint", lambda path: valid_checkpoint())
    monkeypatch.setattr(module, "file_sha256", lambda path: "checkpoint-sha")
    monkeypatch.setattr(module, "find_version", lambda client, tags: existing)
    monkeypatch.setattr(module.mlflow, "MlflowClient", Mock(return_value=object()))
    monkeypatch.setattr(module.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(module.mlflow, "set_experiment", Mock())
    monkeypatch.setattr(module, "evaluate_deep_model", evaluate)

    assert module.register(args) == "30"
    evaluate.assert_not_called()