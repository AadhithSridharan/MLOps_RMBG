"""End-to-end checks against the running container. See conftest.py for setup."""

import base64
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "samples" / "cats.jpg"
GOLDEN = ROOT / "tests" / "smoke" / "golden" / "cats_mask.png"


def test_health(api):
    r = api.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_info_reports_what_is_running(api):
    info = api.get("/info").json()
    assert info["loaded"] is True, info["error"]
    assert info["device"] == "cpu"
    assert len(info["model_revision"]) == 40  # a pinned commit hash, not "main"
    # Proves we are testing the image built from THIS commit, not a stale one.
    if sha := os.environ.get("EXPECTED_GIT_SHA"):
        assert info["git_sha"] == sha
    # Proves the model was found via the Azure ML mount logic, not downloaded.
    if model_dir := os.environ.get("EXPECTED_MODEL_DIR"):
        assert info["model_dir"] == model_dir


def test_remove_background_mask_matches_golden(api):
    # Full path: multipart upload -> decode -> real model -> PNG over HTTP.
    with SAMPLE.open("rb") as f:
        r = api.post(
            "/remove-background",
            files={"file": ("cats.jpg", f, "image/jpeg")},
            params={"output": "mask"},
        )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    assert float(r.headers["X-Inference-Time-Ms"]) > 0

    mask = Image.open(io.BytesIO(r.content))
    assert mask.mode == "L"
    assert mask.size == (640, 480)
    new = np.asarray(mask) > 127
    ref = np.asarray(Image.open(GOLDEN)) > 127
    iou = (new & ref).sum() / (new | ref).sum()
    assert iou > 0.97, f"IoU vs golden mask: {iou:.4f}"


def test_predict_json_returns_rgba_cutout(api):
    # /predict is what the Azure ML endpoint's /score route forwards to.
    payload = {"image_base64": base64.b64encode(SAMPLE.read_bytes()).decode()}
    r = api.post("/predict", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["width"], body["height"]) == (640, 480)
    cutout = Image.open(io.BytesIO(base64.b64decode(body["image_base64"])))
    assert cutout.mode == "RGBA"
    assert cutout.size == (640, 480)


def test_rejects_non_image(api):
    r = api.post("/remove-background", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415
