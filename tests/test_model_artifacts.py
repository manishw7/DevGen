"""Regression: a LoRA adapter folder without weights must not be treated as
usable. PEFT used to receive the local path as if it were a Hub repo id, which
made every recognition request fail with
'Repo id must be in the form repo_name or namespace/repo_name'."""

from pathlib import Path

from backend.trocr_engine import _has_adapter_files


def test_config_only_folder_is_not_an_adapter(tmp_path: Path):
    (tmp_path / "adapter_config.json").write_text("{}")
    assert _has_adapter_files(tmp_path) is False


def test_config_with_weights_is_an_adapter(tmp_path: Path):
    (tmp_path / "adapter_config.json").write_text("{}")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    assert _has_adapter_files(tmp_path) is True


def test_missing_folder_is_not_an_adapter(tmp_path: Path):
    assert _has_adapter_files(tmp_path / "nope") is False
