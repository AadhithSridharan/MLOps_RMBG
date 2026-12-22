"""Unit tests for the HTTP API (app/main.py), using the FakeModel from conftest.py."""

import base64
import io
import subprocess
import sys

from PIL import Image

from app import main
from tests.unit.fakes import make_image


def png_from(content: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(content))
    assert img.format == "PNG"
    return img


# --- ops endpoints -----------------------------------------------------------


def test_health_is_always_ok(client_no_model):
    # Liveness must answer even while the model is still loading.
    r = client_no_model.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ready_returns_503_while_loading(client_no_model):
    r = client_no_model.get("/ready")
    assert r.status_code == 503
    assert "loading" in r.json()["detail"].lower()


def test_ready_reports_load_error(client_no_model, monkeypatch):
    monkeypatch.setitem(main.state, "error", "out of memory")
    r = client_no_model.get("/ready")
    assert r.status_code == 503
    assert "out of memory" in r.json()["detail"]


def test_ready_when_model_loaded(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready"}


def test_info_includes_model_details_when_loaded(client):
    body = client.get("/info").json()
    assert body["loaded"] is True
    assert body["device"] == "fake"  # merged in from model.info()
    assert "git_sha" in body


def test_info_when_not_loaded(client_no_model):
    body = client_no_model.get("/info").json()
    assert body["loaded"] is False
    assert "device" not in body


# --- /remove-background (multipart upload) ------------------------------------


def upload(client, data: bytes, **params):
    return client.post(
        "/remove-background", files={"file": ("img", data, "image/png")}, params=params
    )


def test_remove_background_returns_rgba_png_of_same_size(client):
    r = upload(client, make_image(size=(40, 20)))
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert float(r.headers["X-Inference-Time-Ms"]) >= 0
    img = png_from(r.content)
    assert img.mode == "RGBA"
    assert img.size == (40, 20)
    # Alpha channel = the fake mask: opaque on the left, transparent on the right.
    assert img.getpixel((5, 10))[3] == 255
    assert img.getpixel((35, 10))[3] == 0


def test_remove_background_mask_output(client):
    r = upload(client, make_image(size=(40, 20)), output="mask")
    assert r.status_code == 200
    img = png_from(r.content)
    assert img.mode == "L"
    assert img.size == (40, 20)


def test_jpeg_input_is_accepted(client):
    r = upload(client, make_image(fmt="JPEG"))
    assert r.status_code == 200


def test_exif_rotation_is_applied(client):
    # Phones store photos sideways plus an EXIF "rotate me" tag (Orientation=6 → 90°).
    # The API must rotate first, so the output has the size the user actually sees.
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation tag
    r = upload(client, make_image(size=(40, 20), fmt="JPEG", exif=exif.tobytes()))
    assert r.status_code == 200
    assert png_from(r.content).size == (20, 40)


def test_empty_file_is_rejected(client):
    assert upload(client, b"").status_code == 400


def test_non_image_is_rejected(client):
    r = upload(client, b"definitely not an image")
    assert r.status_code == 415


def test_too_large_file_is_rejected(client, monkeypatch):
    # Instead of sending 20 MB, shrink the limit to 0 MB for this test.
    monkeypatch.setattr(main.settings, "max_upload_mb", 0)
    assert upload(client, make_image()).status_code == 413


def test_invalid_output_param_is_rejected(client):
    assert upload(client, make_image(), output="jpeg").status_code == 422


def test_inference_returns_503_while_model_loading(client_no_model):
    assert upload(client_no_model, make_image()).status_code == 503


# --- /predict (JSON, also what Azure ML's /score forwards to) -----------------


def test_predict_roundtrip(client):
    payload = {"image_base64": base64.b64encode(make_image(size=(40, 20))).decode()}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert (body["width"], body["height"]) == (40, 20)
    assert body["inference_ms"] >= 0
    img = png_from(base64.b64decode(body["image_base64"]))
    assert img.mode == "RGBA"
    assert img.size == (40, 20)


def test_predict_mask_output(client):
    payload = {"image_base64": base64.b64encode(make_image()).decode(), "output": "mask"}
    body = client.post("/predict", json=payload).json()
    assert png_from(base64.b64decode(body["image_base64"])).mode == "L"


def test_predict_rejects_invalid_base64(client):
    r = client.post("/predict", json={"image_base64": "not base64!!"})
    assert r.status_code == 400


def test_predict_rejects_valid_base64_that_is_not_an_image(client):
    payload = {"image_base64": base64.b64encode(b"hello").decode()}
    assert client.post("/predict", json=payload).status_code == 415


def test_predict_requires_image_field(client):
    assert client.post("/predict", json={}).status_code == 422


# --- architecture guard -------------------------------------------------------


def test_importing_the_api_does_not_import_torch():
    # The API imports the model code lazily, so the web server starts fast and these
    # unit tests stay light. Run in a fresh interpreter so other tests can't affect it.
    code = "import sys, app.main; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
