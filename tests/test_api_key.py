"""Access key: no model files are needed because the key is checked before the model."""

from __future__ import annotations

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from skin_disease.api.config import load_settings
from skin_disease.api.main import create_app

KEY = "k" * 32


def _client(api_key: str | None) -> TestClient:
    # Without "with", the lifespan does not run and no checkpoint is loaded.
    return TestClient(create_app(replace(load_settings(), api_key=api_key)))


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": KEY + "x"}])
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/v1/modes"),
        ("GET", "/v1/classes"),
        ("POST", "/v1/predict"),
        ("POST", "/v1/explain"),
    ],
)
def test_model_routes_reject_missing_or_wrong_key(headers: dict, method: str, path: str) -> None:
    files = {"file": ("a.jpg", b"x", "image/jpeg")} if method == "POST" else None
    assert _client(KEY).request(method, path, headers=headers, files=files).status_code == 401


def test_right_key_reaches_the_service() -> None:
    # 503 = past the key check, model not loaded.
    assert _client(KEY).get("/v1/modes", headers={"X-API-Key": KEY}).status_code == 503


def test_local_use_needs_no_key() -> None:
    assert _client(None).get("/v1/modes").status_code == 503


def test_docs_are_closed_and_health_is_open_with_a_key() -> None:
    assert _client(KEY).get("/docs").status_code == 401
    assert _client(KEY).get("/openapi.json").status_code == 401
    assert _client(KEY).get("/").status_code == 200
    assert _client(KEY).get("/health").status_code == 503  # Open, model not loaded.


def test_oversized_upload_is_refused_from_its_length() -> None:
    app = create_app(replace(load_settings(), api_key=KEY, max_upload_bytes=1000))
    files = {"file": ("a.jpg", b"x" * 100_000, "image/jpeg")}
    response = TestClient(app).post("/v1/predict", headers={"X-API-Key": KEY}, files=files)
    assert response.status_code == 413


def test_hosted_server_refuses_to_start_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SKIN_API_KEY", raising=False)
    monkeypatch.setenv("SKIN_REQUIRE_API_KEY", "1")
    with pytest.raises(ValueError, match="required"):
        load_settings()


def test_short_key_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKIN_API_KEY", "short")
    with pytest.raises(ValueError, match="24"):
        load_settings()
