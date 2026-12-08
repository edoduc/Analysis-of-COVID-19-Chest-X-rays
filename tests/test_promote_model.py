import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import promote_model as module
from src.serving.registry import REGISTERED_MODEL


def test_describe_versions_sorts_and_formats_registry_metadata():
    versions = [
        SimpleNamespace(
            version="10",
            run_id="run-10",
            tags={"model_family": "xgb", "features": "stats,hog", "split_manifest_md5": "b" * 32},
        ),
        SimpleNamespace(
            version="2",
            run_id="run-2",
            tags={"model_family": "resnet50", "split_manifest_md5": "a" * 32},
        ),
    ]
    client = Mock()
    client.get_registered_model.return_value = SimpleNamespace(
        aliases={"champion": "2", "candidate": "10"}
    )
    client.search_model_versions.return_value = versions
    client.get_run.side_effect = lambda run_id: SimpleNamespace(
        data=SimpleNamespace(
            metrics=(
                {"val_f1_macro": 0.91234, "test_f1_macro": 0.9, "serving_test_f1_macro": 0.7}
                if run_id == "run-2"
                else {"colab_val_f1_macro": 0.84567}
            )
        )
    )

    rows = module.describe_versions(client)

    assert [row["version"] for row in rows] == ["2", "10"]
    assert rows[0]["aliases"] == "champion"
    assert rows[0]["val_f1"] == "0.9123"
    assert rows[0]["test_f1"] == "0.9000"
    assert rows[0]["serving_f1"] == "0.7000"
    assert rows[0]["split"] == "a" * 8
    assert rows[1]["aliases"] == "candidate"
    assert rows[1]["val_f1"] == "0.8457"
    assert rows[1]["features"] == "stats,hog"


@pytest.mark.parametrize(
    ("arguments", "expected_alias"),
    [
        (["promote_model.py", "--version", "2"], "champion"),
        (["promote_model.py", "--version", "10", "--alias", "staging"], "staging"),
    ],
)
def test_main_promotes_a_valid_version(monkeypatch, capsys, arguments, expected_alias):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.test")
    monkeypatch.setattr(sys, "argv", arguments)
    set_tracking_uri = Mock()
    monkeypatch.setattr(module.mlflow, "set_tracking_uri", set_tracking_uri)
    client = Mock()
    monkeypatch.setattr(module.mlflow, "MlflowClient", lambda: client)

    module.main()

    set_tracking_uri.assert_called_once_with("http://mlflow.test")
    client.get_model_version.assert_called_once_with(REGISTERED_MODEL, arguments[2])
    client.set_registered_model_alias.assert_called_once_with(
        REGISTERED_MODEL, expected_alias, arguments[2]
    )
    assert f"{REGISTERED_MODEL}@{expected_alias} -> version {arguments[2]}" in capsys.readouterr().out


def test_main_requires_mlflow_tracking_uri(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(sys, "argv", ["promote_model.py", "--version", "2"])

    with pytest.raises(SystemExit, match="MLFLOW_TRACKING_URI is not set"):
        module.main()


def test_main_does_not_promote_a_missing_version(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.test")
    monkeypatch.setattr(sys, "argv", ["promote_model.py", "--version", "99"])
    client = Mock()
    client.get_model_version.side_effect = ValueError("version not found")
    monkeypatch.setattr(module.mlflow, "MlflowClient", lambda: client)

    with pytest.raises(ValueError, match="version not found"):
        module.main()

    client.set_registered_model_alias.assert_not_called()