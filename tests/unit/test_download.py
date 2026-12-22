"""Unit tests for the model downloader (app/download.py). Never touches the network."""

import pytest

from app import download


@pytest.fixture
def fake_snapshot_download(monkeypatch):
    """Replace huggingface_hub.snapshot_download with a recorder that writes fake files."""
    calls = []

    def fake(repo_id, revision, local_dir, token, allow_patterns):
        calls.append(
            {
                "repo_id": repo_id,
                "revision": revision,
                "token": token,
                "allow_patterns": allow_patterns,
            }
        )
        (local_dir / "config.json").write_text("{}")
        (local_dir / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setattr(download, "snapshot_download", fake)
    return calls


def write_model(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"weights")


def test_is_model_present(tmp_path):
    assert not download.is_model_present(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    assert not download.is_model_present(tmp_path)  # weights still missing
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    assert download.is_model_present(tmp_path)


def test_ensure_model_skips_download_when_present(tmp_path, fake_snapshot_download):
    write_model(tmp_path)
    assert download.ensure_model(tmp_path, "briaai/RMBG-2.0", token=None) == tmp_path
    assert fake_snapshot_download == []  # no download happened


def test_ensure_model_without_token_fails_clearly(tmp_path, fake_snapshot_download):
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        download.ensure_model(tmp_path / "m", "briaai/RMBG-2.0", token=None)
    assert fake_snapshot_download == []


def test_ensure_model_downloads_only_needed_files(tmp_path, fake_snapshot_download):
    target = tmp_path / "m"
    download.ensure_model(target, "briaai/RMBG-2.0", token="hf_test", revision="abc123")
    assert download.is_model_present(target)
    [call] = fake_snapshot_download
    assert call["repo_id"] == "briaai/RMBG-2.0"
    assert call["token"] == "hf_test"
    assert call["revision"] == "abc123"  # pinned revision is passed through
    assert "model.safetensors" in call["allow_patterns"]
