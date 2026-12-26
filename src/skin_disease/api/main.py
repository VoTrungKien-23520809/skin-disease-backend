"""FastAPI phục vụ hai model DINOv2: ảnh chụp thường (DermNet 23) và kính soi da (HAM10000)."""

from __future__ import annotations

import hashlib
import hmac
import time
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .alert_rule import DEFAULT_MALIGNANT_ALERT_MIN, malignant_in_top3
from .config import Settings, load_settings
from .dinov2_service import DinoV2SkinService, default_mode_specs
from .schemas import (
    ClassesResponse,
    ExplainResponse,
    HealthResponse,
    ModesResponse,
    PredictResponse,
)

Mode = Literal["clinical", "dermoscopy"]
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
# Ngưỡng cảnh báo ác tính trong top-3: 0,15 mặc định, mel ở chế độ soi da 0,07 (xem alert_rule.py).
MALIGNANT_ALERT_MIN = DEFAULT_MALIGNANT_ALERT_MIN
SCOPE_NOTE = {
    "clinical": "23 nhóm bệnh da của bộ DermNet. Mỗi nhóm có thể gộp nhiều bệnh gần nhau.",
    "dermoscopy": "7 loại tổn thương sắc tố của bộ HAM10000, chụp qua kính soi da.",
}
WARNING = (
    "Kết quả do mô hình nghiên cứu đưa ra, không phải chẩn đoán y khoa. "
    "Không tự điều trị dựa trên kết quả này."
)
USAGE_SCOPE = {
    "clinical": {
        "expected_input": "Ảnh cận cảnh vùng da có biểu hiện, đủ sáng, rõ nét, chụp bằng điện thoại.",
        "healthy_class_available": False,
        "closed_set_notice": (
            "Mô hình luôn chọn một trong 23 nhóm đã học, kể cả khi ảnh là da bình thường."
        ),
    },
    "dermoscopy": {
        "expected_input": "Ảnh một nốt/tổn thương chụp qua kính soi da, tổn thương nằm giữa khung.",
        "healthy_class_available": False,
        "closed_set_notice": (
            "Mô hình luôn chọn một trong 7 loại tổn thương đã học; không dùng cho ảnh chụp thường."
        ),
    },
}


def recommendation_for(low_confidence: bool, malignant_in_top3: bool, threshold: float) -> dict:
    if low_confidence:
        return {
            "level": "see_doctor",
            "title": "Chưa chắc chắn, nên đi khám",
            "message": (
                f"Độ tin cậy cao nhất dưới {threshold:.0%}, mô hình chưa đủ chắc chắn để gợi ý. "
                "Bạn nên đến bác sĩ da liễu để được khám trực tiếp."
            ),
        }
    if malignant_in_top3:
        return {
            "level": "see_doctor_soon",
            "title": "Nên đi khám sớm",
            "message": (
                "Trong 3 gợi ý có nhóm tổn thương ác tính hoặc tiền ung thư với khả năng đáng kể. "
                "Hãy đến bác sĩ da liễu để kiểm tra, đừng chờ tổn thương thay đổi."
            ),
        }
    return {
        "level": "reference",
        "title": "Kết quả để tham khảo",
        "message": (
            "Nếu tổn thương kéo dài, lan rộng, đau, chảy máu hoặc thay đổi màu sắc, "
            "hãy đến bác sĩ da liễu."
        ),
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    runtime_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        specs = default_mode_specs(
            runtime_settings.dermnet_run_dir, runtime_settings.ham_run_dir,
            runtime_settings.dermnet_head_path,
        )
        service = DinoV2SkinService(
            specs, runtime_settings.device, runtime_settings.input_gate_path
        )
        await run_in_threadpool(service.load)
        app.state.model_service = service
        yield

    app = FastAPI(
        title="Skin Disease KLTN API",
        description="Inference cho app: ảnh chụp thường (DermNet 23 nhóm) và kính soi da (HAM10000).",
        version="0.6.0",
        lifespan=lifespan,
    )
    @app.middleware("http")
    async def check_before_reading_body(request: Request, call_next):
        # A dependency would run after the whole upload has been received.
        expected = runtime_settings.api_key
        if expected is not None and request.url.path.rstrip("/") not in ("", "/health"):
            given = request.headers.get("x-api-key", "")
            if not hmac.compare_digest(given.encode(), expected.encode()):
                return JSONResponse({"detail": "Thiếu hoặc sai mã truy cập."}, status_code=401)
        length = request.headers.get("content-length", "")
        limit = runtime_settings.max_upload_bytes
        if length.isdigit() and int(length) > limit + 64 * 1024:
            detail = f"Ảnh vượt quá {limit // (1024 * 1024)} MB."
            return JSONResponse({"detail": detail}, status_code=413)
        return await call_next(request)

    # Added last so that it stays outermost and answers browser preflight requests.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(runtime_settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )


    @app.get("/", tags=["system"])
    async def root() -> dict[str, str]:
        return {"service": "Skin Disease KLTN API", "docs": "/docs", "health": "/health"}

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> dict:
        service = _service(request)
        models = [service.model_info(mode) for mode in service.models]
        return {
            "status": "ok",
            "model_loaded": True,
            "device": str(service.device),
            "model": service.model_info("clinical"),
            "models": models,
            "class_count": sum(m["class_count"] for m in models),
            "confidence_threshold": runtime_settings.low_confidence_threshold,
        }

    @app.get("/v1/modes", response_model=ModesResponse, tags=["model"])
    async def modes(request: Request) -> dict:
        return {
            "modes": _service(request).mode_catalog(),
            "confidence_threshold": runtime_settings.low_confidence_threshold,
        }

    @app.get("/v1/classes", response_model=ClassesResponse, tags=["model"])
    async def classes(request: Request, mode: Mode = "clinical") -> dict:
        service = _service(request)
        return {"mode": mode, "classes": service.class_catalog(mode), "scope_note": SCOPE_NOTE[mode]}

    @app.post("/v1/predict", response_model=PredictResponse, tags=["model"])
    async def predict(
        request: Request,
        file: Annotated[UploadFile, File()],
        mode: Annotated[Mode, Query()] = "clinical",
    ) -> dict:
        return await _run(request, file, mode, explain=False)

    @app.post("/v1/explain", response_model=ExplainResponse, tags=["model"])
    async def explain(
        request: Request,
        file: Annotated[UploadFile, File()],
        mode: Annotated[Mode, Query()] = "clinical",
    ) -> dict:
        return await _run(request, file, mode, explain=True)

    async def _run(request: Request, file: UploadFile, mode: str, explain: bool) -> dict:
        service = _service(request)
        image, input_info = await _read_image_upload(file, runtime_settings.max_upload_bytes)
        started = time.perf_counter()
        result = await run_in_threadpool(service.predict, image, mode, 3, explain)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        threshold = runtime_settings.low_confidence_threshold
        confidence = float(result["model_confidence"])
        low = confidence < threshold or bool(result.get("ranking_uncertain"))
        malignant = malignant_in_top3(mode, result["top_predictions"])
        return {
            "request_id": str(uuid4()),
            "mode": mode,
            "mode_label_vi": service.get(mode).spec.label_vi,
            "input": input_info,
            **result,
            "low_confidence": low,
            "confidence_threshold": threshold,
            "malignant_in_top3": malignant,
            "recommendation": recommendation_for(low, malignant, threshold),
            "model": service.model_info(mode),
            "usage_scope": USAGE_SCOPE[mode],
            "warning": WARNING,
            "inference_ms": elapsed_ms,
        }

    return app


def _service(request: Request) -> DinoV2SkinService:
    service = getattr(request.app.state, "model_service", None)
    if not isinstance(service, DinoV2SkinService):
        raise HTTPException(status_code=503, detail="Mô hình chưa sẵn sàng.")
    return service


app = create_app()


async def _read_image_upload(file: UploadFile, max_upload_bytes: int) -> tuple[Image.Image, dict]:
    content_type = (file.content_type or "").lower()
    filename = file.filename or "unnamed-image"
    if content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Chỉ chấp nhận ảnh JPEG, PNG hoặc WebP.",
        )
    try:
        raw_image = await file.read(max_upload_bytes + 1)
    finally:
        await file.close()
    if not raw_image:
        raise HTTPException(status_code=400, detail="File ảnh rỗng.")
    if len(raw_image) > max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Ảnh vượt quá {max_upload_bytes // (1024 * 1024)} MB.",
        )
    try:
        with Image.open(BytesIO(raw_image)) as opened_image:
            opened_image.verify()
        with Image.open(BytesIO(raw_image)) as opened_image:
            image = ImageOps.exif_transpose(opened_image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="File không phải ảnh hợp lệ.") from exc

    return image, {
        "filename": filename,
        "content_type": content_type,
        "size_bytes": len(raw_image),
        "width": image.width,
        "height": image.height,
        "sha256": hashlib.sha256(raw_image).hexdigest(),
    }
