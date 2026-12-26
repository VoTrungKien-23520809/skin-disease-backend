"""Integration tests cho API v4 (hai model DINOv2: ảnh thường và kính soi da)."""

from __future__ import annotations

import base64
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from skin_disease.api.config import DERMNET_RUN_DIR, HAM_RUN_DIR, Settings
from skin_disease.api.main import create_app, recommendation_for


def _jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (320, 240)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color=color).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def client() -> TestClient:
    settings = Settings(
        dermnet_run_dir=DERMNET_RUN_DIR,
        ham_run_dir=HAM_RUN_DIR,
        device="auto",
        max_upload_bytes=1024 * 1024,
        low_confidence_threshold=0.5,
        allowed_origins=("http://localhost",),
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.mark.needs_models
def test_health_lists_both_models(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["model_loaded"] is True
    assert {m["mode"] for m in body["models"]} == {"clinical", "dermoscopy"}
    assert body["confidence_threshold"] == 0.5


@pytest.mark.needs_models
@pytest.mark.parametrize(("mode", "count"), [("clinical", 23), ("dermoscopy", 7)])
@pytest.mark.needs_models
def test_classes_per_mode(client: TestClient, mode: str, count: int) -> None:
    body = client.get("/v1/classes", params={"mode": mode}).json()
    assert body["mode"] == mode
    assert len(body["classes"]) == count
    assert any(item["malignant"] for item in body["classes"])


@pytest.mark.needs_models
@pytest.mark.parametrize("mode", ["clinical", "dermoscopy"])
@pytest.mark.needs_models
def test_explain_returns_top3_threshold_and_gradcam(client: TestClient, mode: str) -> None:
    response = client.post(
        "/v1/explain",
        params={"mode": mode},
        files={"file": ("sample.jpg", _jpeg_bytes((180, 130, 110)), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == mode
    assert len(body["top_predictions"]) == 3
    assert body["explanation"]["target_class_id"] == body["predicted_group"]["class_id"]
    if mode == "clinical":
        assert body["model"]["notebook"] == "NB70 + NB72"
        assert body["model"]["calibration"]["fit_split"] == "validation"
        assert body["model"]["calibration"]["method"] == "temperature_scaled_svm_support"
        assert body["explanation"]["method"] == "Grad-CAM · RBF SVM"
        assert body["confidence_kind"] == "temperature_scaled"
    else:
        assert body["model"]["notebook"] == "NB69"
        assert body["model"]["calibration"] is None
        assert body["confidence_kind"] == "softmax_tta_hflip"
        assert body["explanation"]["method"] == "Grad-CAM"
    probabilities = [item["probability"] for item in body["top_predictions"]]
    assert probabilities == sorted(probabilities, reverse=True)
    assert body["low_confidence"] == (body["model_confidence"] < 0.5)
    assert body["recommendation"]["title"]
    assert base64.b64decode(body["explanation"]["image_base64"])[:2] == b"\xff\xd8"


@pytest.mark.needs_models
def test_unknown_mode_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/v1/predict",
        params={"mode": "xray"},
        files={"file": ("sample.jpg", _jpeg_bytes((10, 10, 10)), "image/jpeg")},
    )
    assert response.status_code == 422


@pytest.mark.needs_models
def test_rejects_non_image(client: TestClient) -> None:
    response = client.post("/v1/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def test_recommendation_levels() -> None:
    assert recommendation_for(True, False, 0.5)["title"] == "Chưa chắc chắn, nên đi khám"
    assert recommendation_for(False, True, 0.5)["level"] == "see_doctor_soon"
    assert recommendation_for(False, False, 0.5)["level"] == "reference"
