"""Unit tests for settings (app/config.py), especially the Azure ML model-mount logic."""

import pytest

from app.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # autouse = applied to every test in this file. Start each test without Azure ML vars.
    monkeypatch.delenv("AZUREML_MODEL_DIR", raising=False)


def make_settings(**kwargs) -> Settings:
    # _env_file=None: ignore your local .env so results don't depend on whose laptop runs them.
    return Settings(_env_file=None, **kwargs)


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("MAX_UPLOAD_MB", "5")
    s = make_settings()
    assert s.device == "cpu"
    assert s.max_upload_mb == 5  # converted from string by pydantic


def test_without_azureml_model_dir_is_unchanged(tmp_path):
    s = make_settings(model_dir=tmp_path / "missing")
    assert s.model_dir == tmp_path / "missing"


def test_azureml_mount_with_model_in_subfolder(tmp_path, monkeypatch):
    # Azure ML mounts the registered model at $AZUREML_MODEL_DIR/<registered folder name>/
    (tmp_path / "RMBG-2.0").mkdir()
    (tmp_path / "RMBG-2.0" / "config.json").write_text("{}")
    monkeypatch.setenv("AZUREML_MODEL_DIR", str(tmp_path))
    s = make_settings(model_dir=tmp_path / "missing")
    assert s.model_dir == tmp_path / "RMBG-2.0"


def test_azureml_mount_with_model_at_root(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setenv("AZUREML_MODEL_DIR", str(tmp_path))
    s = make_settings(model_dir=tmp_path / "missing")
    assert s.model_dir == tmp_path


def test_existing_model_dir_wins_over_azureml(tmp_path, monkeypatch):
    local = tmp_path / "local"
    local.mkdir()
    (local / "config.json").write_text("{}")
    mount = tmp_path / "mount"
    (mount / "RMBG-2.0").mkdir(parents=True)
    (mount / "RMBG-2.0" / "config.json").write_text("{}")
    monkeypatch.setenv("AZUREML_MODEL_DIR", str(mount))
    assert make_settings(model_dir=local).model_dir == local


def test_azureml_mount_without_model_keeps_default(tmp_path, monkeypatch):
    monkeypatch.setenv("AZUREML_MODEL_DIR", str(tmp_path))  # empty mount
    s = make_settings(model_dir=tmp_path / "missing")
    assert s.model_dir == tmp_path / "missing"
