from src.backfill_val_metrics import needs_backfill, read_registered_model


def test_needs_backfill_only_for_deep_models_without_val_f1():
    assert needs_backfill("resnet50", {"test_f1_macro": 0.9})
    assert not needs_backfill("resnet50", {"val_f1_macro": 0.9})
    assert not needs_backfill("rf", {"test_f1_macro": 0.9})


def test_read_registered_model_finds_weights_and_config(tmp_path):
    (tmp_path / "MLmodel").write_text(
        "flavors:\n"
        "  python_function:\n"
        "    artifacts:\n"
        "      weights:\n"
        "        path: artifacts/w.pth\n"
        "    config:\n"
        "      arch: resnet50\n"
        "      img_size: [224, 224]\n",
        encoding="utf-8",
    )
    weights, config = read_registered_model(tmp_path)
    assert weights == tmp_path / "artifacts" / "w.pth"
    assert config == {"arch": "resnet50", "img_size": [224, 224]}
