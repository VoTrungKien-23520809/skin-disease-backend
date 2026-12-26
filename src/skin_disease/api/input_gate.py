"""Linear check that an upload looks like the images each model was built for.

One weight vector per mode is applied to the pooled features the classifier already computes, so the
check adds no network pass. It judges the kind of image only. Healthy skin is accepted on purpose:
rejecting it could be read as "nothing is wrong".
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

REJECTED = {
    "clinical": (
        "Có vẻ đây không phải ảnh da",
        ("Mô hình chỉ học từ ảnh chụp gần vùng da có biểu hiện. "
        "Hãy chụp gần vùng da cần xem, đủ sáng và rõ nét."),
    ),
    "dermoscopy": (
        "Có vẻ đây không phải ảnh kính soi da",
        ("Chế độ này chỉ dùng cho ảnh chụp qua kính soi da. "
        "Nếu bạn chụp bằng camera điện thoại, hãy chọn chế độ Ảnh chụp thường."),
    ),
}


@dataclass(frozen=True)
class InputGate:
    weights: dict[str, Tensor]
    bias: dict[str, float]
    artifact_sha256: str = ""

    def check(self, features: Tensor, mode: str) -> dict:
        """``features`` holds the pooled tokens averaged over the mode's views, shape (1, dim)."""
        score = float(features[0].double() @ self.weights[mode]) + self.bias[mode]
        accepted = score >= 0
        title, message = ("", "") if accepted else REJECTED[mode]
        return {"accepted": accepted, "score": score, "title": title, "message": message}


def load_input_gate(
    path: Path, backbones: dict[str, str], dim: int, device: torch.device
) -> InputGate | None:
    """Return None when the optional file is absent. Refuse one made for other checkpoints."""
    if not path.is_file():
        return None
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if meta["backbone_sha256"] != backbones:
            raise ValueError("Input gate was fitted on different checkpoints")
        weights, bias = {}, {}
        for mode in backbones:
            w, b = data[f"{mode}_weight"], float(data[f"{mode}_bias"])
            if w.shape != (dim,) or not np.isfinite(w).all() or not np.isfinite(b):
                raise ValueError(f"Invalid input gate for {mode}")
            weights[mode] = torch.as_tensor(w, dtype=torch.float64, device=device)
            bias[mode] = b
    return InputGate(weights, bias, digest)
