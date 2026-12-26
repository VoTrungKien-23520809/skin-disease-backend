"""Input gate with small synthetic weights, plus its wiring into the real service."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from skin_disease.api.config import load_settings
from skin_disease.api.dinov2_service import DinoV2SkinService
from skin_disease.api.input_gate import InputGate, load_input_gate
from skin_disease.api.main import create_app

SHA = {"clinical": "a", "dermoscopy": "b"}
CPU = torch.device("cpu")


def _write(path: Path, backbones: dict[str, str] = SHA, dim: int = 4) -> Path:
    np.savez(
        path,
        metadata=json.dumps({"backbone_sha256": backbones}),
        clinical_weight=np.eye(dim)[0], clinical_bias=-1.0,
        dermoscopy_weight=np.eye(dim)[1], dermoscopy_bias=0.0,
    )
    return path


def test_missing_file_disables_the_check(tmp_path: Path) -> None:
    assert load_input_gate(tmp_path / "none.npz", SHA, 4, CPU) is None


def test_score_and_message_depend_on_mode(tmp_path: Path) -> None:
    gate = load_input_gate(_write(tmp_path / "g.npz"), SHA, 4, CPU)
    accepted = gate.check(torch.tensor([[1.0, 0, 0, 0]]), "clinical")
    assert accepted == {"accepted": True, "score": 0.0, "title": "", "message": ""}
    rejected = gate.check(torch.tensor([[0.5, 0, 0, 0]]), "clinical")
    assert rejected["accepted"] is False
    assert rejected["score"] == pytest.approx(-0.5)
    assert rejected["title"] == "Có vẻ đây không phải ảnh da"
    other = gate.check(torch.tensor([[9.0, -1, 0, 0]]), "dermoscopy")
    assert "kính soi da" in other["title"]


def test_gate_for_other_checkpoints_or_size_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "g.npz")
    with pytest.raises(ValueError, match="different checkpoints"):
        load_input_gate(path, {**SHA, "clinical": "z"}, 4, CPU)
    with pytest.raises(ValueError, match="clinical"):
        load_input_gate(path, SHA, 8, CPU)


@pytest.mark.needs_models
@pytest.mark.parametrize("mode", ["clinical", "dermoscopy"])
def test_api_reports_the_check_and_keeps_the_prediction(mode: str) -> None:
    buffer = BytesIO()
    Image.new("RGB", (320, 240), (180, 130, 110)).save(buffer, format="JPEG")

    def send(client: TestClient) -> dict:
        files = {"file": ("a.jpg", buffer.getvalue(), "image/jpeg")}
        response = client.post("/v1/predict", params={"mode": mode}, files=files)
        assert response.status_code == 200
        return response.json()

    with TestClient(create_app(load_settings())) as client:
        service = client.app.state.model_service
        zeros = torch.zeros(1536, dtype=torch.float64, device=service.device)
        bodies = []
        for bias in (1.0, -1.0):
            service.gate = InputGate({mode: zeros}, {mode: bias})
            bodies.append(send(client))
        service.gate = None
        bodies.append(send(client))
    assert [b["input_check"] and b["input_check"]["accepted"] for b in bodies] == [True, False, None]
    assert bodies[0]["top_predictions"] == bodies[1]["top_predictions"] == bodies[2]["top_predictions"]


class _TinyBackbone:
    """Turns image columns into tokens, so a mirrored image gives different features."""

    def dinov2(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=pixel_values.mean(2).transpose(1, 2))

    def classifier(self, feats: torch.Tensor) -> torch.Tensor:
        return feats[:, :3]


class _TinySvm:
    def __call__(self, feats: torch.Tensor) -> torch.Tensor:
        return feats[:, :3]

    support = __call__


@pytest.mark.parametrize(("mode", "tta"), [("clinical", "none"), ("dermoscopy", "hflip")])
def test_gate_gets_the_mean_over_the_views_of_the_mode(mode: str, tta: str) -> None:
    """Runs the real predict code on a tiny backbone, so it needs no model files."""
    pixels = torch.rand(3, 4, 5, generator=torch.Generator().manual_seed(0))
    names = ["a", "b", "c"]
    service = DinoV2SkinService({}, "cpu")
    service.models[mode] = SimpleNamespace(
        model=_TinyBackbone(), svm=_TinySvm() if mode == "clinical" else None, tta=tta,
        calibration={"temperature": 1.0, "method": "temperature_scaled_svm_support"},
        eval_transform=lambda _: pixels, class_order=names,
        spec=SimpleNamespace(display_vi=dict.fromkeys(names, ""), malignant=()),
    )
    seen = []

    class SpyGate:
        def check(self, features: torch.Tensor, _mode: str) -> dict:
            seen.append(features)
            return {"accepted": True}

    service.gate = SpyGate()
    service.predict(Image.new("RGB", (5, 4)), mode)

    def features(view: torch.Tensor) -> torch.Tensor:
        columns = view.mean(1)
        return torch.cat((columns[:, 0], columns[:, 1:].mean(1)))

    one, mirrored = features(pixels), features(pixels.flip(2))
    assert not torch.allclose(one, mirrored)
    expected = (one + mirrored) / 2 if tta == "hflip" else one
    assert torch.allclose(seen[0], expected[None])


@pytest.mark.needs_models
def test_dermoscopy_check_averages_both_mirrored_views() -> None:
    noise = np.random.default_rng(0).integers(0, 255, (12, 16, 3), dtype=np.uint8)
    image = Image.fromarray(noise).resize((448, 448), Image.Resampling.BICUBIC)
    with TestClient(create_app(load_settings())) as client:
        service = client.app.state.model_service
        weight = torch.linspace(-1, 1, 1536, dtype=torch.float64, device=service.device)
        service.gate = InputGate(dict.fromkeys(SHA, weight), dict.fromkeys(SHA, 0.0))
        mirrored = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        def gap(mode: str) -> float:
            a, b = (service.predict(i, mode)["input_check"]["score"] for i in (image, mirrored))
            return abs(a - b)

        assert gap("dermoscopy") < 1e-2 < gap("clinical")
