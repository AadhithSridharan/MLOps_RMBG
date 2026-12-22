"""Integration tests talk to a RUNNING container over HTTP, like a real client would.

They are "black-box": nothing here imports `app`. Whatever the image contains is what gets
tested, so packaging mistakes (missing files, wrong deps, env vars, permissions) show up here.

Local run:  start the container (see README), then:  pytest tests/integration
Settings via env vars:
  API_URL             where the API is (default http://localhost:8000)
  EXPECTED_GIT_SHA    if set, /info must report exactly this commit
  EXPECTED_MODEL_DIR  if set, /info must report the model was loaded from exactly here
"""

import os

import httpx
import pytest

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


def _unavailable(msg: str):
    if os.environ.get("CI"):
        pytest.fail(msg)  # in CI the container must be up; never skip silently
    pytest.skip(msg)


@pytest.fixture(scope="session")
def api() -> httpx.Client:
    # Generous timeout: one CPU inference at 1024 px takes ~30 s.
    with httpx.Client(base_url=API_URL, timeout=180) as client:
        try:
            r = client.get("/ready", timeout=5)
        except httpx.HTTPError as e:
            _unavailable(f"API not reachable at {API_URL}: {e!r}")
        if r.status_code != 200:
            _unavailable(f"API at {API_URL} is not ready: {r.status_code} {r.text}")
        yield client
