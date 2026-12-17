from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src import register_model as module
from src.config import DEFAULT_CLASSES, EXPERIMENTS, PROCESSED_DIRS


def cfg(tmp_path, variant="masked", arch="resnet50"):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"weights")
    return {
        "name": f"{arch}_{variant}_weights",
        "arch": arch,
        "data_variant": variant,
        "checkpoint": checkpoint,
        "preprocessing": module.ARCH_PREPROCESSING[arch],
        "description": "test model",
    }


# --- model_cfg_for_checkpoint ------------------------------------------------ #
def test_model_cfg_uses_the_folder_as_architecture_and_defaults_to_masked(tmp_path):
    ckpt = tmp_path / "resnet50" / "run_42.pt"

    c = module.model_cfg_for_checkpoint(ckpt)

    assert c["arch"] == "resnet50"
    assert c["data_variant"] == "masked"
    assert c["name"] == "resnet50_masked_run_42"
    assert c["checkpoint"] == ckpt.resolve()
    assert c["preprocessing"] == "grayscale3+imagenet_norm"


def test_model_cfg_detects_a_no_mask_subfolder(tmp_path):
    c = module.model_cfg_for_checkpoint(tmp_path / "custom_cnn" / "no_mask" / "best.pt")

    assert c["arch"] == "custom_cnn"
    assert c["data_variant"] == "no_mask"
    assert c["name"] == "custom_cnn_no_mask_best"
    assert c["preprocessing"] == "grayscale3"


def test_model_cfg_prefers_explicit_architecture_and_variant(tmp_path):
    c = module.model_cfg_for_checkpoint(tmp_path / "anything" / "w.pt", arch="custom_cnn", data_variant="no_mask")

    assert (c["arch"], c["data_variant"]) == ("custom_cnn", "no_mask")


def test_model_cfg_rejects_unknown_architecture_and_variant(tmp_path):
    with pytest.raises(ValueError, match="Unknown architecture 'vit'"):
        module.model_cfg_for_checkpoint(tmp_path / "vit" / "w.pt")
    with pytest.raises(ValueError, match="Unknown data variant"):
        module.model_cfg_for_checkpoint(tmp_path / "resnet50" / "w.pt", data_variant="blurred")


# --- checkpoint checks ------------------------------------------------------- #
def test_check_checkpoint_accepts_matching_and_bare_checkpoints(tmp_path):
    c = cfg(tmp_path, "no_mask")
    module.check_checkpoint(
        {"split_manifest_md5": "split-1", "classes": DEFAULT_CLASSES, "data_variant": "no_mask"}, c, "split-1"
    )
    module.check_checkpoint({"epoch": 5}, c, "split-1")
    module.check_checkpoint([1, 2, 3], c, "split-1")


@pytest.mark.parametrize(
    "checkpoint, message",
    [
        ({"split_manifest_md5": "old-split"}, "test metrics would be leaked"),
        ({"classes": list(reversed(DEFAULT_CLASSES))}, "class order"),
        ({"data_variant": "no_mask"}, "records data_variant 'no_mask'"),
    ],
)
def test_check_checkpoint_rejects_contradicting_lineage(tmp_path, checkpoint, message):
    with pytest.raises(ValueError, match=message):
        module.check_checkpoint(checkpoint, cfg(tmp_path, "masked"), "split-1")


def test_image_size_reads_int_or_square_tuple_and_defaults_to_224():
    assert module.image_size({"img_size": (256, 256)}) == 256
    assert module.image_size({"img_size": 299}) == 299
    assert module.image_size({"epoch": 1}) == 224
    assert module.image_size([1, 2]) == 224
    with pytest.raises(ValueError, match="square"):
        module.image_size({"img_size": (224, 256)})


def test_colab_metrics_keeps_only_convertible_known_metrics():
    checkpoint = {"val_acc": "0.91", "epoch": 8, "train_loss": None, "other": 10}

    assert module.colab_metrics(checkpoint) == {"colab_val_acc": 0.91, "colab_epoch": 8.0}
    assert module.colab_metrics(None) == {}


# --- predictions cache ------------------------------------------------------- #
def test_get_predictions_loads_cached_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "CACHE_DIR", tmp_path)
    c = {"name": "resnet50_masked_w", "checkpoint": tmp_path / "w.pt", "arch": "resnet50"}
    np.savez(tmp_path / "preds_resnet50_masked_w_123456789abc_abcdef012345.npz", y_true=[0, 1], y_pred=[0, 2])
    monkeypatch.setattr(module, "evaluate_deep_model", Mock(side_effect=AssertionError("cache should avoid inference")))

    y_true, y_pred = module.get_predictions(c, "123456789abcdef", "abcdef0123456789", object())

    np.testing.assert_array_equal(y_pred, [0, 2])


def test_get_predictions_runs_and_caches_each_split(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "CACHE_DIR", tmp_path)
    c = {"name": "custom_cnn_no_mask_w", "checkpoint": tmp_path / "w.pt", "arch": "custom_cnn"}
    loader = object()
    evaluate = Mock(return_value=(np.array([0, 1]), np.array([0, 0]), np.empty((2, 4))))
    monkeypatch.setattr(module, "evaluate_deep_model", evaluate)

    module.get_predictions(c, "123456789abcdef", "abcdef0123456789", loader, split="validation", img_size=256, batch_size=8)

    evaluate.assert_called_once_with(
        c["checkpoint"], arch="custom_cnn", img_size=(256, 256), batch_size=8,
        device_name=None, loader=loader, split="validation",
    )
    assert (tmp_path / "preds_custom_cnn_no_mask_w_123456789abc_abcdef012345_validation.npz").exists()


# --- register ---------------------------------------------------------------- #
def test_register_requires_the_checkpoint(tmp_path):
    c = cfg(tmp_path)
    c["checkpoint"] = tmp_path / "missing.pt"

    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        module.register(c, object(), object(), {"split_manifest_md5": "split-1"})


def test_register_skips_an_existing_version_with_the_variant_in_its_key(tmp_path, monkeypatch):
    seen = {}

    def find_version(client, tags):
        seen.update(tags)
        return SimpleNamespace(version="9")

    monkeypatch.setattr(module, "file_sha256", lambda path: "artifact-sha")
    monkeypatch.setattr(module, "find_version", find_version)
    monkeypatch.setattr(module, "read_checkpoint", Mock(side_effect=AssertionError("should skip")))

    version = module.register(cfg(tmp_path, "no_mask"), object(), object(), {"split_manifest_md5": "split-1"})

    assert version == "9"
    assert seen["data_variant"] == "no_mask"
    assert seen["artifact_sha256"] == "artifact-sha"


def test_register_scores_both_splits_logs_lineage_and_packages(tmp_path, monkeypatch):
    c = cfg(tmp_path, "no_mask", arch="custom_cnn")
    fingerprint = {"split_manifest_md5": "split-1", "processed_data_md5": "data-1"}
    checkpoint_data = {"split_manifest_md5": "split-1", "val_f1_macro": 0.9, "img_size": (224, 224)}
    predictions = np.arange(len(DEFAULT_CLASSES))
    calls = {name: Mock() for name in ("set_tags", "log_params", "log_metrics", "log_dict", "log_artifact")}
    for name, mock in calls.items():
        monkeypatch.setattr(module.mlflow, name, mock)
    run = SimpleNamespace(info=SimpleNamespace(run_id="run-1"))
    monkeypatch.setattr(module.mlflow, "start_run", Mock(return_value=nullcontext(run)))
    monkeypatch.setattr(module, "file_sha256", lambda path: "artifact-sha")
    monkeypatch.setattr(module, "find_version", lambda client, tags: None)
    monkeypatch.setattr(module, "read_checkpoint", lambda path: checkpoint_data)
    splits = []

    def get_predictions(*args, split="test", **kwargs):
        splits.append(split)
        return predictions, predictions

    monkeypatch.setattr(module, "get_predictions", get_predictions)
    monkeypatch.setattr(module, "log_test_dataset", Mock())
    monkeypatch.setattr(module, "compute_metrics", lambda *a, prefix="test": {f"{prefix}_f1_macro": 1.0})
    monkeypatch.setattr(module, "plot_confusion_matrix", Mock())
    packaged = Mock(return_value="33")
    monkeypatch.setattr(module, "log_and_register", packaged)
    client = object()

    version = module.register(c, client, object(), fingerprint)

    assert version == "33"
    assert splits == ["test", "validation"]
    tags = calls["set_tags"].call_args_list[0].args[0]
    assert tags["model_family"] == "custom_cnn"
    assert tags["data_variant"] == "no_mask"
    assert tags["processed_data_md5"] == "data-1"
    logged = [call.args[0] for call in calls["log_metrics"].call_args_list]
    assert {"colab_val_f1_macro": 0.9} in logged
    assert {"val_f1_macro": 1.0} in logged and {"test_f1_macro": 1.0} in logged
    kwargs = packaged.call_args.kwargs
    assert kwargs["expected_test_pred"] is predictions
    assert kwargs["lineage_tags"]["data_variant"] == "no_mask"
    assert kwargs["model_config"]["img_size"] == [224, 224]
    assert kwargs["client"] is client


# --- main -------------------------------------------------------------------- #
def test_main_requires_a_checkpoint():
    with pytest.raises(SystemExit):
        module.main([])


def test_main_requires_mlflow_tracking_uri(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI is not set"):
        module.main(["--checkpoint", str(tmp_path / "resnet50" / "w.pt")])


@pytest.mark.parametrize("variant", ["masked", "no_mask"])
def test_main_uses_the_images_and_experiment_of_the_variant(tmp_path, monkeypatch, variant):
    folder = tmp_path / "resnet50" / ("no_mask" if variant == "no_mask" else "")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.test")
    monkeypatch.setattr(module.mlflow, "set_tracking_uri", Mock())
    loader = SimpleNamespace(
        fingerprint=Mock(return_value={"split_manifest_md5": "s"}), split_frame=Mock(return_value=[1, 2])
    )
    dirs = []
    monkeypatch.setattr(module, "DatasetLoader", lambda processed_dir: dirs.append(processed_dir) or loader)
    client = SimpleNamespace(get_experiment_by_name=Mock(return_value=object()))
    monkeypatch.setattr(module.mlflow, "MlflowClient", lambda: client)
    set_experiment = Mock()
    monkeypatch.setattr(module.mlflow, "set_experiment", set_experiment)
    register = Mock(return_value="40")
    monkeypatch.setattr(module, "register", register)

    assert module.main(["--checkpoint", str(folder / "w.pt")]) == "40"

    assert dirs == [PROCESSED_DIRS[variant]]
    set_experiment.assert_called_once_with(EXPERIMENTS[variant])
    assert register.call_args.args[0]["data_variant"] == variant
