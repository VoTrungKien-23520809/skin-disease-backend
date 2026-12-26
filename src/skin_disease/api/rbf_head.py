"""NB72: differentiable reproduction of StandardScaler + multiclass SVC.decision_function."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn


def pool_tokens(hidden: Tensor) -> Tensor:
    hidden = hidden.float()
    return torch.cat((hidden[:, 0], hidden[:, 1:].mean(1)), dim=1)


class RbfHead(nn.Module):
    """libsvm stores coefficients by support-vector class, not by pair."""

    def __init__(self, *, mean, scale, gamma, sv, dual, intercept, counts):
        super().__init__()
        n, dim = sv.shape
        k = len(counts)
        pairs = list(combinations(range(k), 2))
        if (
            k < 3
            or counts.sum() != n
            or np.any(counts <= 0)
            or mean.shape != (dim,)
            or scale.shape != (dim,)
            or dual.shape != (k - 1, n)
            or intercept.shape != (len(pairs),)
            or np.any(scale <= 0)
            or gamma <= 0
        ):
            raise ValueError("Invalid RBF head dimensions or scale")
        self.gamma = float(gamma)
        bounds = np.r_[0, counts.cumsum()]
        coef = np.zeros((n, len(pairs)))
        signs = np.zeros((len(pairs), k))
        for p, (i, j) in enumerate(pairs):
            a = slice(bounds[i], bounds[i + 1])
            b = slice(bounds[j], bounds[j + 1])
            coef[a, p], coef[b, p] = dual[j - 1, a], dual[i, b]
            signs[p, i], signs[p, j] = 1, -1
        for key, value in {
            "mean": mean,
            "scale": scale,
            "sv": sv,
            "coef": coef,
            "intercept": intercept,
            "signs": signs,
            "norm2": (sv**2).sum(1),
        }.items():
            if not np.isfinite(value).all():
                raise ValueError(f"Invalid SVM array: {key}")
            self.register_buffer(key, torch.as_tensor(value, dtype=torch.float64))
        if not math.isfinite(self.gamma):
            raise ValueError("Invalid RBF gamma")

    def margins(self, features: Tensor) -> Tensor:
        z = ((features.float() - self.mean.float()) / self.scale.float()).double()
        dist = z.square().sum(1, keepdim=True) + self.norm2 - 2 * (z @ self.sv.T)
        return torch.exp(-self.gamma * dist.clamp_min(0)) @ self.coef + self.intercept

    def support(self, features: Tensor) -> Tensor:
        """Continuous one-vs-one support per class (sum of signed pair margins)."""
        return self.margins(features) @ self.signs

    def forward(self, features: Tensor) -> Tensor:
        # Match StandardScaler's two in-place operations on NB72 float32 features.
        z = ((features.float() - self.mean.float()) / self.scale.float()).double()
        dist = z.square().sum(1, keepdim=True) + self.norm2 - 2 * (z @ self.sv.T)
        margins = torch.exp(-self.gamma * dist.clamp_min(0)) @ self.coef + self.intercept
        # sklearn OVR uses one vote per pair and a continuous tie-break in (-1/3,1/3).
        # Votes are locally constant. Grad-CAM differentiates the continuous part
        # of this exact decision score, not a surrogate linear classifier.
        votes = (margins >= 0).double() @ self.signs + (self.signs < 0).sum(0)
        support = margins @ self.signs
        return votes + support / (3 * (1 + support.abs()))


def load_nb72(path: Path, checkpoint_hash: str, experiment: dict, tta: str, device: torch.device):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Install the private checkpoint bundle as described in README.md.")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        with np.load(f, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            if (
                meta["backbone_sha256"] != checkpoint_hash
                or meta["class_order"] != experiment["class_order"]
                or meta["split_sha256"] != experiment["split_manifest_sha256"]
                or meta["image_size"] != experiment["image_size"]
                or tta != "none"
                or len(meta["class_order"]) != len(data["counts"])
                or data["sv"].shape[1] != 1536
                or not 0 < meta["temperature"] < 100
            ):
                raise ValueError("NB72 artifact incompatible with NB70 backbone, split or settings")
            head = RbfHead(**{k: data[k] for k in data.files if k != "metadata"})
    calibration = {
        "method": "temperature_scaled_svc_ovr",
        "temperature": meta["temperature"],
        "fit_split": "validation",
        "artifact_sha256": digest,
    }
    # Điểm OVR của sklearn gần như bậc thang (số phiếu), nên softmax của nó cho ~57% với
    # 99,7% ảnh. Độ tin cậy hiển thị lấy từ phần liên tục (support), hiệu chỉnh trên validation.
    sidecar = path.with_name(path.stem + "_support_calibration.json")
    if sidecar.is_file():
        extra = json.loads(sidecar.read_text(encoding="utf-8"))
        if extra.get("artifact_sha256") != digest or not 0 < extra["temperature"] < 100:
            raise ValueError("Support calibration does not match NB72 artifact")
        calibration = {
            "method": "temperature_scaled_svm_support",
            "temperature": extra["temperature"],
            "fit_split": "validation",
            "artifact_sha256": digest,
            "ranking": "sklearn_ovr_votes",
            "validation_nll": extra["validation_nll"],
        }
    return head.eval().to(device), meta["metrics"], calibration
