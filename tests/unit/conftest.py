"""Shared fixtures for unit tests.

conftest.py is special to pytest: fixtures defined here are available to every test
in this folder without importing them. A test asks for a fixture by naming it as an
argument, e.g. `def test_x(client): ...`.
"""

import pytest
from fastapi.testclient import TestClient

from app import main
from tests.unit.fakes import FakeModel


@pytest.fixture
def client(monkeypatch) -> TestClient:
    """API client with the fake model already 'loaded'.

    monkeypatch undoes every change after the test, so tests can't leak state into each other.
    We deliberately do NOT use `with TestClient(...)`: that would run the app's lifespan,
    which starts loading the real model in a background thread.
    """
    monkeypatch.setitem(main.state, "model", FakeModel())
    monkeypatch.setitem(main.state, "error", None)
    return TestClient(main.app)


@pytest.fixture
def client_no_model(monkeypatch) -> TestClient:
    """API client in the 'model still loading' state."""
    monkeypatch.setitem(main.state, "model", None)
    monkeypatch.setitem(main.state, "error", None)
    return TestClient(main.app)
