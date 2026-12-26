"""Public response schemas for the inference API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClassInfo(BaseModel):
    class_id: int
    target_name: str
    display_name_vi: str
    malignant: bool = False


class PredictionItem(ClassInfo):
    probability: float = Field(ge=0.0, le=1.0)


class ModelInfo(BaseModel):
    name: str
    checkpoint_sha256: str
    validation_macro_f1: float | None = None
    global_epoch: int | None = None
    calibration: dict | None = None
    mode: str
    dataset: str
    notebook: str
    image_size: int
    tta: str
    class_count: int
    test_accuracy: float | None = None
    test_top3_accuracy: float | None = None
    test_macro_f1: float | None = None


class InputInfo(BaseModel):
    filename: str
    content_type: str
    size_bytes: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    sha256: str


class UsageScope(BaseModel):
    expected_input: str
    healthy_class_available: bool
    closed_set_notice: str


class ModeInfo(BaseModel):
    mode: str
    label_vi: str
    description_vi: str
    dataset: str
    class_count: int
    test_accuracy: float | None = None
    test_top3_accuracy: float | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    model: ModelInfo
    models: list[ModelInfo]
    class_count: int
    confidence_threshold: float


class ModesResponse(BaseModel):
    modes: list[ModeInfo]
    confidence_threshold: float


class ClassesResponse(BaseModel):
    mode: str
    classes: list[ClassInfo]
    scope_note: str


class Recommendation(BaseModel):
    level: str  # "see_doctor" | "see_doctor_soon" | "reference"
    title: str
    message: str


class InputCheck(BaseModel):
    accepted: bool
    score: float
    title: str
    message: str


class PredictResponse(BaseModel):
    request_id: str
    mode: str
    mode_label_vi: str
    input: InputInfo
    predicted_group: PredictionItem
    top_predictions: list[PredictionItem]
    model_confidence: float = Field(ge=0.0, le=1.0)
    raw_model_confidence: float = Field(ge=0.0, le=1.0)
    confidence_kind: str
    # None when the server has no input gate file.
    input_check: InputCheck | None = None
    low_confidence: bool
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    malignant_in_top3: bool
    recommendation: Recommendation
    model: ModelInfo
    usage_scope: UsageScope
    warning: str
    inference_ms: int


class ExplanationInfo(BaseModel):
    method: str
    target_class_id: int
    target_name: str
    display_name_vi: str
    image_format: str
    preview_base64: str | None = None
    image_base64: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    interpretation_notice: str


class ExplainResponse(PredictResponse):
    explanation: ExplanationInfo
