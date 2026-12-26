"""Inference cho hai model DINOv2-Base đã fine-tune (NB69 HAM10000, NB70 DermNet 23 nhóm).

- Chế độ ``clinical`` (ảnh chụp thường bằng điện thoại): model DermNet 23 nhóm, 392 px, NB70 + SVM NB72.
- Chế độ ``dermoscopy`` (ảnh qua kính soi da): model HAM10000 7 lớp, 448 px, NB69.

Grad-CAM DermNet lấy gradient điểm quyết định SVM, HAM giữ nguyên logit NB69.
Resize cạnh ngắn (bicubic) -> CenterCrop vuông -> chuẩn hóa ImageNet; TTA lấy trung bình softmax;
Grad-CAM lấy đầu vào attention (``norm1``) của khối Transformer cuối.
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms
from transformers import Dinov2Config, Dinov2ForImageClassification

from .config import DERMNET_HEAD, DERMNET_RUN_DIR, HAM_RUN_DIR
from .input_gate import InputGate, load_input_gate
from .rbf_head import RbfHead, load_nb72, pool_tokens

MODEL_ID = "facebook/dinov2-base"
MODEL_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
PATCH = 14
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

DERMNET23_VI = {
    "Acne and Rosacea Photos": "Mụn trứng cá và chứng đỏ mặt (rosacea)",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions":
        "Dày sừng quang hóa, ung thư biểu mô tế bào đáy và tổn thương ác tính khác",
    "Atopic Dermatitis Photos": "Viêm da cơ địa",
    "Bullous Disease Photos": "Bệnh da bóng nước",
    "Cellulitis Impetigo and other Bacterial Infections": "Viêm mô bào, chốc lở và nhiễm khuẩn da",
    "Eczema Photos": "Chàm (eczema)",
    "Exanthems and Drug Eruptions": "Phát ban và dị ứng thuốc",
    "Hair Loss Photos Alopecia and other Hair Diseases": "Rụng tóc và bệnh về tóc",
    "Herpes HPV and other STDs Photos": "Herpes, HPV và bệnh lây qua đường tình dục",
    "Light Diseases and Disorders of Pigmentation": "Bệnh do ánh sáng và rối loạn sắc tố",
    "Lupus and other Connective Tissue diseases": "Lupus và bệnh mô liên kết",
    "Melanoma Skin Cancer Nevi and Moles": "Melanoma, ung thư da và nốt ruồi",
    "Nail Fungus and other Nail Disease": "Nấm móng và bệnh về móng",
    "Poison Ivy Photos and other Contact Dermatitis": "Viêm da tiếp xúc",
    "Psoriasis pictures Lichen Planus and related diseases": "Vảy nến, lichen phẳng và bệnh liên quan",
    "Scabies Lyme Disease and other Infestations and Bites": "Ghẻ, bệnh Lyme, ký sinh trùng và côn trùng cắn",
    "Seborrheic Keratoses and other Benign Tumors": "Dày sừng tiết bã và u lành tính",
    "Systemic Disease": "Biểu hiện da của bệnh toàn thân",
    "Tinea Ringworm Candidiasis and other Fungal Infections": "Nấm da (lác, hắc lào, candida)",
    "Urticaria Hives": "Mày đay (nổi mề đay)",
    "Vascular Tumors": "U mạch máu",
    "Vasculitis Photos": "Viêm mạch",
    "Warts Molluscum and other Viral Infections": "Mụn cóc, u mềm lây và nhiễm virus da",
}
DERMNET23_MALIGNANT = {
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
    "Melanoma Skin Cancer Nevi and Moles",
}

HAM7_VI = {
    "akiec": "Dày sừng quang hóa / bệnh Bowen",
    "bcc": "Ung thư biểu mô tế bào đáy",
    "bkl": "Dày sừng lành tính",
    "df": "U xơ da",
    "mel": "Ung thư hắc tố (melanoma)",
    "nv": "Nốt ruồi lành tính",
    "vasc": "Tổn thương mạch máu",
}
HAM7_MALIGNANT = {"akiec", "bcc", "mel"}


@dataclass(frozen=True)
class ModeSpec:
    mode: str
    label_vi: str
    description_vi: str
    run_dir: Path
    display_vi: dict[str, str]
    malignant: frozenset[str]
    dataset: str
    notebook: str
    head_path: Path | None = None


@dataclass
class LoadedModel:
    spec: ModeSpec
    model: Dinov2ForImageClassification
    class_order: list[str]
    image_size: int
    tta: str
    checkpoint_sha256: str
    best_epoch: int | None
    test_accuracy: float | None
    test_top3_accuracy: float | None
    test_macro_f1: float | None
    eval_transform: transforms.Compose = field(repr=False)
    display_transform: transforms.Compose = field(repr=False)
    svm: RbfHead | None = field(default=None, repr=False)
    calibration: dict | None = None
    validation_macro_f1: float | None = None


def default_mode_specs(
    dermnet_dir: Path = DERMNET_RUN_DIR,
    ham_dir: Path = HAM_RUN_DIR,
    head_path: Path = DERMNET_HEAD,
) -> dict[str, ModeSpec]:
    return {
        "clinical": ModeSpec(
            mode="clinical",
            label_vi="Ảnh chụp thường",
            description_vi="Ảnh chụp bằng camera điện thoại. Model DermNet, 23 nhóm bệnh da.",
            run_dir=dermnet_dir,
            display_vi=DERMNET23_VI,
            malignant=frozenset(DERMNET23_MALIGNANT),
            dataset="DermNet 23 nhóm",
            notebook="NB70 + NB72",
            head_path=head_path,
        ),
        "dermoscopy": ModeSpec(
            mode="dermoscopy",
            label_vi="Ảnh kính soi da",
            description_vi="Ảnh chụp qua kính soi da (dermoscope). Model HAM10000, 7 loại tổn thương.",
            run_dir=ham_dir,
            display_vi=HAM7_VI,
            malignant=frozenset(HAM7_MALIGNANT),
            dataset="HAM10000 7 lớp",
            notebook="NB69",
        ),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dinov2_config(num_labels: int) -> Dinov2Config:
    try:
        config = Dinov2Config.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    except Exception:  # noqa: BLE001 - không có cache thì dựng cấu hình ViT-B/14 tương đương
        config = Dinov2Config(
            hidden_size=768, num_hidden_layers=12, num_attention_heads=12, mlp_ratio=4,
            patch_size=PATCH, image_size=518, layerscale_value=1.0, use_swiglu_ffn=False,
        )
    config.num_labels = num_labels
    return config


class DinoV2SkinService:
    """Giữ hai model DINOv2 và tuần tự hóa các lần suy luận trên cùng thiết bị."""

    def __init__(
        self, specs: dict[str, ModeSpec], device: str = "auto", gate_path: Path | None = None
    ) -> None:
        self.specs = specs
        self.gate_path = gate_path
        self.gate: InputGate | None = None
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.models: dict[str, LoadedModel] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        for mode, spec in self.specs.items():
            self.models[mode] = self._load_one(spec)
        if self.gate_path is not None:
            self.gate = load_input_gate(
                self.gate_path,
                {mode: m.checkpoint_sha256 for mode, m in self.models.items()},
                2 * next(iter(self.models.values())).model.config.hidden_size,
                self.device,
            )

    def _load_one(self, spec: ModeSpec) -> LoadedModel:
        checkpoint = spec.run_dir / "best_model.pt"
        config_path = spec.run_dir / "experiment_config.json"
        lock_path = spec.run_dir / "selection_lock.json"
        summary_path = spec.run_dir / "test_summary.json"
        for needed in (checkpoint, config_path, lock_path):
            if not needed.is_file():
                raise FileNotFoundError(f"Thiếu {needed} cho chế độ {spec.mode}")

        experiment = json.loads(config_path.read_text(encoding="utf-8"))
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        class_order = list(experiment["class_order"])
        size = int(experiment["image_size"])
        missing = [name for name in class_order if name not in spec.display_vi]
        if missing:
            raise ValueError(f"Thiếu tên tiếng Việt cho: {missing}")

        sha = _sha256(checkpoint)
        expected = lock.get("best_model_sha256")
        if expected and expected != sha:
            raise RuntimeError(f"{checkpoint} khác checkpoint đã khóa trong selection_lock.json")

        model = Dinov2ForImageClassification(_dinov2_config(len(class_order)))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(self.device).eval()

        eval_transform = transforms.Compose([
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop((size, size)),
            transforms.ToTensor(),
            NORMALIZE,
        ])
        display_transform = transforms.Compose([
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop((size, size)),
        ])
        selected = summary.get("test_selected", {})
        svm, calibration, val_f1 = None, None, None
        if spec.mode == "clinical":
            if spec.head_path is None:
                raise ValueError("DermNet requires the NB72 SVM head")
            svm, metrics, calibration = load_nb72(
                spec.head_path, sha, experiment, lock["tta"], self.device
            )
            selected = metrics["test"]
            val_f1 = metrics["validation"]["macro_f1"]
        loaded = LoadedModel(
            svm=svm, calibration=calibration, validation_macro_f1=val_f1,
            spec=spec, model=model, class_order=class_order, image_size=size,
            tta=str(lock.get("tta", "none")), checkpoint_sha256=sha,
            best_epoch=lock.get("best_epoch"),
            test_accuracy=selected.get("accuracy"),
            test_top3_accuracy=selected.get("top3_accuracy"),
            test_macro_f1=selected.get("macro_f1"),
            eval_transform=eval_transform, display_transform=display_transform,
        )
        with torch.inference_mode():
            out = self._scores(loaded, torch.zeros(1, 3, size, size, device=self.device))
        if out.shape != (1, len(class_order)):
            raise RuntimeError(f"Đầu ra model {spec.mode} sai kích thước: {tuple(out.shape)}")
        return loaded

    # --------------------------------------------------------------- helpers
    def get(self, mode: str) -> LoadedModel:
        try:
            return self.models[mode]
        except KeyError as exc:
            raise KeyError(mode) from exc

    def model_info(self, mode: str) -> dict[str, Any]:
        m = self.get(mode)
        return {
            "name": (f"DINOv2-Base + RBF SVM · {m.spec.dataset}" if m.svm is not None
                     else f"DINOv2-Base · {m.spec.dataset}"),
            "checkpoint_sha256": m.checkpoint_sha256,
            "validation_macro_f1": m.validation_macro_f1,
            "global_epoch": m.best_epoch,
            "calibration": m.calibration,
            "mode": mode,
            "dataset": m.spec.dataset,
            "notebook": m.spec.notebook,
            "image_size": m.image_size,
            "tta": m.tta,
            "class_count": len(m.class_order),
            "test_accuracy": m.test_accuracy,
            "test_top3_accuracy": m.test_top3_accuracy,
            "test_macro_f1": m.test_macro_f1,
        }

    def class_catalog(self, mode: str) -> list[dict[str, Any]]:
        m = self.get(mode)
        return [
            {
                "class_id": index,
                "target_name": name,
                "display_name_vi": m.spec.display_vi[name],
                "malignant": name in m.spec.malignant,
            }
            for index, name in enumerate(m.class_order)
        ]

    def mode_catalog(self) -> list[dict[str, Any]]:
        return [
            {
                "mode": mode,
                "label_vi": m.spec.label_vi,
                "description_vi": m.spec.description_vi,
                "dataset": m.spec.dataset,
                "class_count": len(m.class_order),
                "test_accuracy": m.test_accuracy,
                "test_top3_accuracy": m.test_top3_accuracy,
            }
            for mode, m in self.models.items()
        ]

    def _item(self, m: LoadedModel, class_id: int, probability: float) -> dict[str, Any]:
        name = m.class_order[class_id]
        return {
            "class_id": class_id,
            "target_name": name,
            "display_name_vi": m.spec.display_vi[name],
            "probability": float(probability),
            "malignant": name in m.spec.malignant,
        }

    def _views(self, m: LoadedModel, pixels: torch.Tensor) -> torch.Tensor:
        if m.tta == "hflip":
            return torch.cat([pixels, torch.flip(pixels, dims=[3])])
        if m.tta == "dihedral8":
            views = []
            for k in range(4):
                rotated = torch.rot90(pixels, k, dims=[2, 3])
                views += [rotated, torch.flip(rotated, dims=[3])]
            return torch.cat(views)
        return pixels

    # -------------------------------------------------------------- predict
    @staticmethod
    def _scores(m: LoadedModel, pixels: torch.Tensor) -> torch.Tensor:
        if m.svm is not None:
            hidden = m.model.dinov2(pixel_values=pixels).last_hidden_state
            return m.svm(pool_tokens(hidden))
        return m.model(pixel_values=pixels).logits.float()

    def predict(self, image: Image.Image, mode: str, top_k: int = 3,
                explain: bool = False) -> dict[str, Any]:
        m = self.get(mode)
        rgb = image.convert("RGB")
        pixels = m.eval_transform(rgb).unsqueeze(0).to(self.device)
        with self._lock:
            uncertain = False
            with torch.inference_mode():
                if m.svm is not None:
                    feats = pool_tokens(m.model.dinov2(pixel_values=pixels).last_hidden_state)
                    votes = m.svm(feats)[0].cpu()
                    temp = m.calibration["temperature"]
                    if m.calibration["method"] == "temperature_scaled_svm_support":
                        probabilities = (m.svm.support(feats)[0] / temp).softmax(-1).cpu()
                    else:
                        probabilities = (votes / temp).softmax(-1).cpu()
                    raw = probabilities
                    order = torch.argsort(votes, descending=True)
                    # Thứ hạng theo phiếu SVM (đúng NB72); nếu điểm liên tục chọn lớp khác thì báo chưa chắc.
                    uncertain = int(probabilities.argmax()) != int(order[0])
                else:
                    hidden = m.model.dinov2(pixel_values=self._views(m, pixels)).last_hidden_state
                    # Same two steps as Dinov2ForImageClassification, keeping the pooled features.
                    feats = pool_tokens(hidden)
                    scores = m.model.classifier(feats).float()
                    raw = scores.softmax(dim=-1).mean(dim=0).cpu()
                    probabilities = raw
                    order = torch.argsort(probabilities, descending=True)
                # Same features the gate was fitted on: the mean over the views used for this mode.
                pooled = feats.mean(dim=0, keepdim=True)
                input_check = self.gate.check(pooled, mode) if self.gate is not None else None
            target = int(order[0])
            heatmap = self._gradcam(m, pixels, target) if explain else None

        top_k = max(1, min(top_k, len(m.class_order)))
        top_i = order[:top_k]
        predictions = [self._item(m, int(i), float(probabilities[int(i)])) for i in top_i]
        result: dict[str, Any] = {
            "predicted_group": predictions[0],
            "top_predictions": predictions,
            "model_confidence": predictions[0]["probability"],
            "raw_model_confidence": float(raw[target]),
            "confidence_kind": "temperature_scaled" if m.svm is not None else "softmax_tta_" + m.tta,
            "ranking_uncertain": uncertain,
            "input_check": input_check,
        }
        if heatmap is not None:
            preview = m.display_transform(rgb)
            result["explanation"] = {
                "method": "Grad-CAM · RBF SVM" if m.svm is not None else "Grad-CAM",
                "target_class_id": target,
                "target_name": m.class_order[target],
                "display_name_vi": m.spec.display_vi[m.class_order[target]],
                "image_format": "image/jpeg",
                "preview_base64": _jpeg_b64(preview),
                "image_base64": _jpeg_b64(_overlay(preview, heatmap)),
                "width": m.image_size,
                "height": m.image_size,
                "interpretation_notice": (
                    "Bản đồ phản ánh phần liên tục của điểm SVM cho nhóm dự đoán. "
                    "Phiếu bầu rời rạc không có gradient. Vùng màu không phải ranh giới tổn thương."
                ) if m.svm is not None else (
                    "Vùng màu nóng là nơi ảnh hưởng nhiều nhất đến dự đoán của mô hình, "
                    "không phải ranh giới tổn thương do bác sĩ xác nhận."
                ),
            }
        return result

    def _gradcam(self, m: LoadedModel, pixels: torch.Tensor, target: int) -> np.ndarray:
        """Grad-CAM cho ViT: trọng số kênh = trung bình gradient trên patch token (giống NB71/NB72)."""
        layer = m.model.dinov2.encoder.layer[-1].norm1
        store: dict[str, torch.Tensor] = {}
        handle = layer.register_forward_hook(lambda _m, _i, out: store.__setitem__("a", out))
        try:
            with torch.enable_grad():
                scores = self._scores(m, pixels)
                (grads,) = torch.autograd.grad(scores[0, target], store["a"])
        finally:
            handle.remove()
        grid = m.image_size // PATCH
        activations = store["a"][:, 1:].detach().float()
        grads = grads[:, 1:].float()
        weights = grads.mean(dim=1, keepdim=True)
        cam = F.relu((weights * activations).sum(dim=-1)).reshape(1, 1, grid, grid)
        cam = F.interpolate(cam, size=(m.image_size, m.image_size), mode="bilinear",
                            align_corners=False)[0, 0]
        low, high = cam.min(), cam.max()
        cam = (cam - low) / (high - low).clamp_min(1e-8)
        return cam.cpu().numpy()


def _jet(values: np.ndarray) -> np.ndarray:
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def _overlay(preview: Image.Image, cam: np.ndarray) -> Image.Image:
    base = np.asarray(preview.convert("RGB")).astype(np.float32)
    heat = _jet(cam).astype(np.float32)
    alpha = (0.25 + 0.35 * cam)[..., None]
    mixed = base * (1 - alpha) + heat * alpha
    return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))


def _jpeg_b64(image: Image.Image) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
