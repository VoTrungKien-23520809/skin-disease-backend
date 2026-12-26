"""Runtime configuration for the local inference API (NB70 + NB72 và NB69)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINTS = PROJECT_ROOT / "checkpoints"
DERMNET_RUN_DIR = CHECKPOINTS / "dermnet"
HAM_RUN_DIR = CHECKPOINTS / "ham"
DERMNET_HEAD = CHECKPOINTS / "dermnet_nb72_rbf.npz"
INPUT_GATE = CHECKPOINTS / "input_gate.npz"

# Ngưỡng hiển thị của bản demo. Thống kê độ phủ của đầu tuyến tính không áp dụng cho SVM.
DEFAULT_CONFIDENCE_THRESHOLD = 0.50


def _read_positive_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    value = int(raw_value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _read_probability(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    value = float(raw_value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


def _read_api_key() -> str | None:
    value = os.getenv("SKIN_API_KEY", "").strip()
    if not value:
        # The Docker image sets this, so a hosted server cannot start open by mistake.
        if os.getenv("SKIN_REQUIRE_API_KEY", "").strip().lower() not in ("", "0", "false"):
            raise ValueError("SKIN_API_KEY is required because SKIN_REQUIRE_API_KEY is set")
        return None
    if len(value) < 24 or not value.isascii():
        raise ValueError("SKIN_API_KEY must have at least 24 ASCII characters")
    return value


def _read_origins() -> tuple[str, ...]:
    raw_value = os.getenv(
        "SKIN_ALLOWED_ORIGINS",
        "http://localhost,http://127.0.0.1,http://localhost:3000,http://localhost:8080",
    )
    return tuple(origin.strip() for origin in raw_value.split(",") if origin.strip())


@dataclass(frozen=True)
class Settings:
    dermnet_run_dir: Path
    ham_run_dir: Path
    device: str
    max_upload_bytes: int
    low_confidence_threshold: float
    allowed_origins: tuple[str, ...]
    dermnet_head_path: Path = DERMNET_HEAD
    input_gate_path: Path = INPUT_GATE
    # None = no key needed, for local use only.
    api_key: str | None = None


def load_settings() -> Settings:
    """Load settings from environment variables with safe local defaults."""

    return Settings(
        dermnet_run_dir=Path(os.getenv("SKIN_DERMNET_RUN_DIR", str(DERMNET_RUN_DIR))).expanduser(),
        ham_run_dir=Path(os.getenv("SKIN_HAM_RUN_DIR", str(HAM_RUN_DIR))).expanduser(),
        device=os.getenv("SKIN_DEVICE", "auto").strip().lower(),
        max_upload_bytes=_read_positive_int("SKIN_MAX_UPLOAD_BYTES", 10 * 1024 * 1024),
        low_confidence_threshold=_read_probability(
            "SKIN_LOW_CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD
        ),
        allowed_origins=_read_origins(),
        dermnet_head_path=Path(os.getenv("SKIN_DERMNET_HEAD", str(DERMNET_HEAD))).expanduser(),
        input_gate_path=Path(os.getenv("SKIN_INPUT_GATE", str(INPUT_GATE))).expanduser(),
        api_key=_read_api_key(),
    )
