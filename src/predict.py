"""Inference and uncertainty-aware prediction module for MoroccoSign AI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.dataset import build_transforms
from src.model import MoroccoSignCNN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "moroccosign_cnn_best.pt"
DEFAULT_CATALOG = PROJECT_ROOT / "backend" / "sign_catalog.json"
DEFAULT_CALIBRATION = PROJECT_ROOT / "models" / "uncertainty_config.json"


class SignPredictor:
    """Loads trained MoroccoSignCNN checkpoint and performs calibrated inference."""

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        catalog_path: Path = DEFAULT_CATALOG,
        calibration_path: Path = DEFAULT_CALIBRATION,
        confidence_threshold: float | None = None,
        entropy_threshold: float | None = None,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.num_classes = int(ckpt["num_classes"])
        self.img_size = int(ckpt["img_size"])
        self.mean = tuple(float(x) for x in ckpt["channel_mean"])
        self.std = tuple(float(x) for x in ckpt["channel_std"])
        self.id_to_label: dict[int, str] = {int(k): v for k, v in ckpt["id_to_label"].items()}

        self.model = MoroccoSignCNN(num_classes=self.num_classes).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.transform = build_transforms(
            img_size=self.img_size, mean=self.mean, std=self.std, train=False
        )
        self.catalog: dict[str, dict[str, str]] = json.loads(
            Path(catalog_path).read_text(encoding="utf-8")
        )

        # Load calibrated thresholds if available
        cal_conf = 0.60
        cal_ent = 0.45
        if Path(calibration_path).exists():
            cal = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
            cal_conf = float(cal.get("confidence_threshold", cal_conf))
            cal_ent = float(cal.get("entropy_threshold", cal_ent))

        self.confidence_threshold = (
            confidence_threshold if confidence_threshold is not None else cal_conf
        )
        self.entropy_threshold = (
            entropy_threshold if entropy_threshold is not None else cal_ent
        )

    def _lookup_catalog(self, class_key: str) -> dict[str, str]:
        if class_key in self.catalog:
            return self.catalog[class_key]
        pretty = class_key.replace("-", " ").title()
        return {
            "name_fr": pretty,
            "name_ar": pretty,
            "category_fr": "Signalisation routière",
            "category_ar": "إشارة مرورية",
            "explanation_fr": f"Panneau identifié comme « {pretty} ».",
            "explanation_ar": f"علامة مرورية مصنفة تحت: {pretty}.",
        }

    @torch.inference_mode()
    def predict_image(self, image: Image.Image, top_k: int = 3) -> dict[str, Any]:
        """Predict traffic sign class with confidence, normalized entropy, and AR/FR explanation."""
        rgb = image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        low_variance = float(arr.std()) < 0.02

        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        sorted_idx = np.argsort(probs)[::-1]
        top_idx = int(sorted_idx[0])
        confidence = float(probs[top_idx])
        second_prob = float(probs[sorted_idx[1]]) if len(sorted_idx) > 1 else 0.0
        margin = confidence - second_prob

        max_entropy = math.log(self.num_classes) if self.num_classes > 1 else 1.0
        entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        norm_entropy = entropy / max_entropy

        reasons: list[str] = []
        if low_variance:
            reasons.append("low_image_detail")
        if confidence < self.confidence_threshold:
            reasons.append("low_confidence")
        if norm_entropy > self.entropy_threshold:
            reasons.append("high_entropy")
        is_uncertain = len(reasons) > 0

        top_predictions = []
        for idx in sorted_idx[:top_k]:
            cls_key = self.id_to_label[int(idx)]
            meta = self._lookup_catalog(cls_key)
            top_predictions.append(
                {
                    "class_key": cls_key,
                    "confidence": round(float(probs[int(idx)]), 4),
                    "name_fr": meta["name_fr"],
                    "name_ar": meta["name_ar"],
                }
            )

        best_key = self.id_to_label[top_idx]
        best_meta = self._lookup_catalog(best_key)

        if is_uncertain:
            return {
                "status": "uncertain",
                "is_uncertain": True,
                "uncertainty_reasons": reasons,
                "predicted_class": "unknown_or_uncertain",
                "candidate_class": best_key,
                "confidence": round(confidence, 4),
                "margin": round(margin, 4),
                "norm_entropy": round(norm_entropy, 4),
                "thresholds": {
                    "confidence_threshold": self.confidence_threshold,
                    "entropy_threshold": self.entropy_threshold,
                },
                "name_fr": "Panneau inconnu ou incertain",
                "name_ar": "علامة غير معروفة أو غير مؤكدة",
                "category_fr": "Prédiction incertaine",
                "category_ar": "تصنيف غير مؤكد",
                "explanation_fr": (
                    "Le système n'est pas suffisamment certain de l'identification de ce panneau "
                    f"(confiance {confidence * 100:.1f}%, entropie normalisée {norm_entropy:.2f}). "
                    "Il peut s'agir d'un panneau absent de la base d'entraînement, d'une image floue, "
                    "trop éloignée ou fortement obstruée."
                ),
                "explanation_ar": (
                    "النظام غير متأكد بما يكفي من التعرف على هذه العلامة "
                    f"(نسبة الثقة {confidence * 100:.1f}%). "
                    "قد تكون العلامة غير مدرجة في قاعدة التدريب، أو أن الصورة غير واضحة أو بعيدة أو محجوبة جزئياً."
                ),
                "top_predictions": top_predictions,
            }

        return {
            "status": "recognized",
            "is_uncertain": False,
            "uncertainty_reasons": [],
            "predicted_class": best_key,
            "candidate_class": best_key,
            "confidence": round(confidence, 4),
            "margin": round(margin, 4),
            "norm_entropy": round(norm_entropy, 4),
            "thresholds": {
                "confidence_threshold": self.confidence_threshold,
                "entropy_threshold": self.entropy_threshold,
            },
            "name_fr": best_meta["name_fr"],
            "name_ar": best_meta["name_ar"],
            "category_fr": best_meta["category_fr"],
            "category_ar": best_meta["category_ar"],
            "explanation_fr": best_meta["explanation_fr"],
            "explanation_ar": best_meta["explanation_ar"],
            "top_predictions": top_predictions,
        }
