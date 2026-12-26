"""Quy tắc cảnh báo ác tính trong ba gợi ý.

Ngưỡng mặc định 0,15 áp dụng cho mọi nhóm ác tính/tiền ung thư. Riêng lớp mel của chế độ
kính soi da dùng ngưỡng 0,07. Ngưỡng này được chọn trên 801 ảnh validation HAM10000 theo
tiêu chí ghi trước (NB82, protocol_locked_before_sweep.json),
rồi mới đánh giá một lần trên tập kiểm tra. Mô hình, nhãn Top-1 và Top-3 không đổi.

Module không phụ thuộc torch/FastAPI để kiểm thử độc lập.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

DEFAULT_MALIGNANT_ALERT_MIN = 0.15
MALIGNANT_ALERT_MIN_BY_MODE: dict[str, dict[str, float]] = {
    "dermoscopy": {"mel": 0.07},
}


def alert_threshold(mode: str, target_name: str) -> float:
    return MALIGNANT_ALERT_MIN_BY_MODE.get(mode, {}).get(target_name, DEFAULT_MALIGNANT_ALERT_MIN)


def malignant_in_top3(mode: str, top_predictions: Iterable[Mapping]) -> bool:
    """True nếu một nhóm ác tính trong ba gợi ý đạt ngưỡng cảnh báo của nhóm đó."""
    return any(
        bool(item["malignant"])
        and float(item["probability"]) >= alert_threshold(mode, str(item["target_name"]))
        for item in top_predictions
    )
