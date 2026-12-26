"""Kiểm thử quy tắc cảnh báo ác tính (không cần torch/FastAPI)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from skin_disease.api.alert_rule import alert_threshold, malignant_in_top3

HAM = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
HAM_MALIGNANT = {"akiec", "bcc", "mel"}
NB69 = Path(__file__).resolve().parents[1] / "checkpoints/regression/test_proba_hflip.npy"


def _item(name: str, p: float, malignant: bool | None = None) -> dict:
    return {"target_name": name, "probability": p,
            "malignant": name in HAM_MALIGNANT if malignant is None else malignant}


def test_thresholds_per_mode() -> None:
    assert alert_threshold("dermoscopy", "mel") == 0.07
    assert alert_threshold("dermoscopy", "bcc") == 0.15
    assert alert_threshold("dermoscopy", "akiec") == 0.15
    assert alert_threshold("clinical", "Melanoma Skin Cancer Nevi and Moles") == 0.15


@pytest.mark.parametrize(
    ("p_mel", "expected"), [(0.069, False), (0.07, True), (0.10, True), (0.15, True)]
)
def test_dermoscopy_mel_boundary(p_mel: float, expected: bool) -> None:
    top3 = [_item("nv", 0.85), _item("mel", p_mel), _item("bkl", 0.02)]
    assert malignant_in_top3("dermoscopy", top3) is expected


def test_bcc_akiec_keep_old_threshold() -> None:
    assert not malignant_in_top3("dermoscopy", [_item("nv", 0.8), _item("bcc", 0.10), _item("mel", 0.05)])
    assert malignant_in_top3("dermoscopy", [_item("nv", 0.8), _item("akiec", 0.15), _item("bkl", 0.05)])


def test_clinical_mode_unchanged() -> None:
    top3 = [_item("Eczema Photos", 0.80, False),
            _item("Melanoma Skin Cancer Nevi and Moles", 0.10, True),
            _item("Psoriasis", 0.05, False)]
    assert not malignant_in_top3("clinical", top3)
    top3[1]["probability"] = 0.15
    assert malignant_in_top3("clinical", top3)


@pytest.mark.needs_models
@pytest.mark.skipif(not NB69.is_file(), reason="Không có xác suất NB69 đã lưu")
def test_matches_phase5b_test_result() -> None:
    """Áp dụng đúng logic máy chủ lên xác suất NB69 (TTA lật ngang) đã lưu: 219 / 6 / 14 ảnh mel."""
    probs = np.load(NB69)
    labels = NB69.with_name("ham_test_labels.txt").read_text(encoding="ascii").splitlines()
    assert probs.shape == (len(labels), len(HAM)) == (2003, 7)
    counts = {"see_doctor": 0, "see_doctor_soon": 0, "reference": 0}
    for p, y in zip(probs, labels, strict=True):
        if y != "mel":
            continue
        order = np.argsort(-p)[:3]
        top3 = [_item(HAM[i], float(p[i])) for i in order]
        if top3[0]["probability"] < 0.5:
            counts["see_doctor"] += 1
        elif malignant_in_top3("dermoscopy", top3):
            counts["see_doctor_soon"] += 1
        else:
            counts["reference"] += 1
    assert counts == {"see_doctor": 6, "see_doctor_soon": 219, "reference": 14}
