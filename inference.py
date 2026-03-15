"""
inference.py — Multi-framework inference adapters.

All framework imports (ultralytics, torch, anomalib) are LAZY (inside __init__)
so this module can be imported on any machine regardless of what is installed.
A missing optional dependency only raises when that specific adapter is instantiated.
"""

import os
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
from PIL import Image

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ── Result types ───────────────────────────────────────────────────────────────

@dataclass
class Detection:
    """Single bounding-box detection — populated by YOLO only."""
    class_name:  str
    confidence:  float
    bbox_xyxy:   List[float]   # [x1, y1, x2, y2] pixels


@dataclass
class InspectionResult:
    status:           str            # "PASS" or "FAIL"
    framework:        str            # "yolo" | "dinov2_fewshot" | "patchcore" | "efficientad"
    confidence_avg:   float          # YOLO: mean box conf. Anomaly: 1 - norm_score
    anomaly_score:    Optional[float]# None for YOLO
    threshold_used:   float
    detections:       List[Detection]# Empty list for anomaly models
    annotated_image:  Image.Image    # YOLO box overlay or anomaly heatmap
    model_label:      str
    raw_scores:       dict = field(default_factory=dict)


# ── Base class ─────────────────────────────────────────────────────────────────

class BaseInferenceAdapter:
    model_label: str = "unknown"

    def predict(self, image: Image.Image) -> InspectionResult:
        raise NotImplementedError

    def warmup(self) -> None:
        pass

    @property
    def is_loaded(self) -> bool:
        return False


# ── YOLO Adapter ───────────────────────────────────────────────────────────────

class YOLOAdapter(BaseInferenceAdapter):
    """Wraps ultralytics YOLO. Exact inference logic from original app.py."""

    def __init__(self, model_path: str, conf_threshold: float = 0.25):
        from ultralytics import YOLO  # lazy import
        abs_path = _resolve(model_path)
        self._model = YOLO(abs_path)
        self._conf  = conf_threshold
        self.model_label = os.path.basename(model_path)
        logger.info(f"YOLOAdapter loaded: {abs_path}")

    def predict(self, image: Image.Image) -> InspectionResult:
        results = self._model.predict(image, conf=self._conf, verbose=False)
        boxes   = results[0].boxes
        names   = self._model.names

        detections: List[Detection] = []
        confs: List[float] = []
        for box in boxes:
            cls_id = int(box.cls)
            conf   = float(box.conf)
            detections.append(Detection(
                class_name=names[cls_id],
                confidence=round(conf, 3),
                bbox_xyxy=[round(x, 1) for x in box.xyxy[0].tolist()],
            ))
            confs.append(conf)

        try:
            annot = Image.fromarray(results[0].plot())
        except Exception:
            annot = image.copy()

        avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
        status   = "FAIL" if detections else "PASS"

        return InspectionResult(
            status=status,
            framework="yolo",
            confidence_avg=avg_conf,
            anomaly_score=None,
            threshold_used=self._conf,
            detections=detections,
            annotated_image=annot,
            model_label=self.model_label,
            raw_scores={"total_detections": len(detections)},
        )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None


# ── DINOv2 Few-Shot Adapter ────────────────────────────────────────────────────

class DINOv2FewShotAdapter(BaseInferenceAdapter):
    """
    Frozen DINOv2 backbone as feature extractor.
    Artifact: .npz file with keys {mean, cov_inv, threshold, variant}.
    Created by training/train_dinov2.py.
    Pass/Fail: Mahalanobis distance > threshold → FAIL.
    """

    def __init__(self, artifact_path: str):
        abs_path = _resolve(artifact_path)
        data = np.load(abs_path, allow_pickle=True)
        self._mean      = data["mean"].astype(np.float32)
        self._cov_inv   = data["cov_inv"].astype(np.float32)
        self._threshold = float(data["threshold"])
        self._variant   = str(data["variant"])
        self.model_label = os.path.basename(artifact_path)
        self._backbone   = None
        self._processor  = None
        logger.info(f"DINOv2FewShotAdapter loaded: {abs_path} (threshold={self._threshold:.4f})")

    def warmup(self) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel
        hf_name = _dinov2_hf_name(self._variant)
        self._processor = AutoImageProcessor.from_pretrained(hf_name)
        self._backbone  = AutoModel.from_pretrained(hf_name)
        self._backbone.eval()
        if torch.cuda.is_available():
            self._backbone = self._backbone.cuda()
        logger.info(f"DINOv2 backbone warmed up ({hf_name})")

    def predict(self, image: Image.Image) -> InspectionResult:
        import torch
        if self._backbone is None:
            self.warmup()

        feat  = self._extract_cls(image)            # (d,) float32 numpy
        diff  = feat - self._mean
        score = float(np.sqrt(diff @ self._cov_inv @ diff))
        status = "FAIL" if score > self._threshold else "PASS"

        conf_proxy = max(0.0, min(1.0, 1.0 - score / max(self._threshold * 2, 1e-8)))
        annot = _scalar_heatmap(image, score, self._threshold)

        return InspectionResult(
            status=status,
            framework="dinov2_fewshot",
            confidence_avg=round(conf_proxy, 3),
            anomaly_score=round(score, 4),
            threshold_used=self._threshold,
            detections=[],
            annotated_image=annot,
            model_label=self.model_label,
            raw_scores={"mahalanobis": score, "threshold": self._threshold},
        )

    def _extract_cls(self, image: Image.Image) -> np.ndarray:
        import torch
        inputs = self._processor(images=image.convert("RGB"), return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        with torch.no_grad():
            out = self._backbone(**inputs)
        # CLS token = first token of last_hidden_state
        return out.last_hidden_state[:, 0, :].squeeze().cpu().numpy().astype(np.float32)

    @property
    def is_loaded(self) -> bool:
        return self._backbone is not None


# ── Anomalib Adapter (PatchCore & EfficientAD) ────────────────────────────────

class AnomalibAdapter(BaseInferenceAdapter):
    """
    Unified adapter for Anomalib algorithms.
    algorithm: "Patchcore" or "EfficientAd"
    model_dir: directory produced by anomalib training (contains weights/model.ckpt)
    """

    def __init__(self, model_dir: str, algorithm: str, threshold: float = 0.5):
        self._model_dir = _resolve(model_dir)
        self._algorithm = algorithm
        self._threshold = threshold
        self.model_label = f"{algorithm}@{os.path.basename(model_dir)}"
        self._inferencer = None
        logger.info(f"AnomalibAdapter ready: {algorithm} at {model_dir}")

    def warmup(self) -> None:
        from anomalib.deploy import TorchInferencer
        ckpt = os.path.join(self._model_dir, "weights", "lightning", "model.ckpt")
        if not os.path.exists(ckpt):
            # Try alternate path layout
            ckpt = os.path.join(self._model_dir, "model.ckpt")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Anomalib checkpoint not found in {self._model_dir}")
        self._inferencer = TorchInferencer(path=ckpt, device="auto")
        logger.info(f"AnomalibAdapter warmed up: {ckpt}")

    def predict(self, image: Image.Image) -> InspectionResult:
        if self._inferencer is None:
            self.warmup()

        img_np = np.array(image.convert("RGB"))
        predictions = self._inferencer.predict(image=img_np)
        score       = float(predictions.pred_score)
        status      = "FAIL" if score >= self._threshold else "PASS"

        conf_proxy = max(0.0, min(1.0, 1.0 - score))
        anomaly_map = predictions.anomaly_map if hasattr(predictions, "anomaly_map") else None
        annot = _anomaly_heatmap(image, anomaly_map, score, self._threshold)

        return InspectionResult(
            status=status,
            framework=self._algorithm.lower(),
            confidence_avg=round(conf_proxy, 3),
            anomaly_score=round(score, 4),
            threshold_used=self._threshold,
            detections=[],
            annotated_image=annot,
            model_label=self.model_label,
            raw_scores={
                "pred_score":      score,
                "algorithm":       self._algorithm,
                "anomaly_map_max": float(anomaly_map.max()) if anomaly_map is not None else None,
            },
        )

    @property
    def is_loaded(self) -> bool:
        return self._inferencer is not None


# ── Heatmap utilities ──────────────────────────────────────────────────────────

def _scalar_heatmap(original: Image.Image, score: float, threshold: float) -> Image.Image:
    """For DINOv2: scalar score → full-image tinted heatmap overlay."""
    try:
        import matplotlib.cm as cm
        arr       = np.array(original.convert("RGB"), dtype=np.float32) / 255.0
        intensity = min(1.0, score / max(threshold * 1.5, 1e-8))
        heatmap   = np.array(cm.jet(intensity)[:3], dtype=np.float32)
        overlay   = np.ones_like(arr) * heatmap
        blended   = (arr * (1 - 0.45 * intensity) + overlay * 0.45 * intensity).clip(0, 1)
        result    = Image.fromarray((blended * 255).astype(np.uint8))

        # Add score text overlay
        from PIL import ImageDraw, ImageFont
        draw  = ImageDraw.Draw(result)
        color = (220, 50, 50) if score > threshold else (50, 200, 80)
        draw.rectangle([8, 8, 220, 34], fill=(0, 0, 0, 160))
        draw.text((12, 10), f"Score: {score:.3f}  Thresh: {threshold:.3f}", fill=color)
        return result
    except Exception:
        return original.copy()


def _anomaly_heatmap(original: Image.Image, anomaly_map, score: float, threshold: float) -> Image.Image:
    """For Anomalib: spatial anomaly map → jet heatmap blended over original."""
    try:
        import matplotlib.cm as cm
        orig_arr = np.array(original.convert("RGB"), dtype=np.float32) / 255.0
        H, W     = orig_arr.shape[:2]

        if anomaly_map is not None and anomaly_map.size > 0:
            amap = anomaly_map.astype(np.float32)
            vmin, vmax = amap.min(), amap.max()
            amap_norm  = (amap - vmin) / max(vmax - vmin, 1e-8)
            amap_pil   = Image.fromarray((amap_norm * 255).astype(np.uint8)).resize(
                (W, H), Image.Resampling.BILINEAR
            )
            amap_resized = np.array(amap_pil).astype(np.float32) / 255.0
        else:
            intensity    = min(1.0, score / max(threshold * 1.5, 1e-8))
            amap_resized = np.full((H, W), intensity, dtype=np.float32)

        heat_rgba = cm.jet(amap_resized)
        heat_rgb  = heat_rgba[:, :, :3].astype(np.float32)
        blended   = (orig_arr * 0.55 + heat_rgb * 0.45).clip(0, 1)
        result    = Image.fromarray((blended * 255).astype(np.uint8))

        from PIL import ImageDraw
        draw  = ImageDraw.Draw(result)
        color = (220, 50, 50) if score >= threshold else (50, 200, 80)
        draw.rectangle([8, 8, 220, 34], fill=(0, 0, 0, 160))
        draw.text((12, 10), f"Score: {score:.3f}  Thresh: {threshold:.3f}", fill=color)
        return result
    except Exception:
        return original.copy()


# ── Factory ────────────────────────────────────────────────────────────────────

def load_adapter(config_entry: dict) -> BaseInferenceAdapter:
    """
    config_entry (one entry from model_config.json stations section):
    {
        "framework":  "yolo" | "dinov2_fewshot" | "patchcore" | "efficientad",
        "model_path": "relative/path/to/model",
        "threshold":  0.25
    }
    """
    fw      = config_entry["framework"]
    path    = config_entry["model_path"]
    thresh  = float(config_entry.get("threshold", 0.25))

    if fw == "yolo":
        return YOLOAdapter(path, conf_threshold=thresh)
    elif fw == "dinov2_fewshot":
        return DINOv2FewShotAdapter(path)
    elif fw == "patchcore":
        return AnomalibAdapter(path, algorithm="Patchcore", threshold=thresh)
    elif fw == "efficientad":
        return AnomalibAdapter(path, algorithm="EfficientAd", threshold=thresh)
    else:
        raise ValueError(f"Unknown framework '{fw}'. "
                         f"Supported: yolo, dinov2_fewshot, patchcore, efficientad")


# ── Utilities ──────────────────────────────────────────────────────────────────

def _resolve(path: str) -> str:
    """If path is relative, resolve from BASE_DIR."""
    if os.path.isabs(path):
        return path
    return os.path.join(BASE_DIR, path)


def _dinov2_hf_name(variant: str) -> str:
    """Map torch.hub variant name → HuggingFace model ID."""
    mapping = {
        "dinov2_vits14": "facebook/dinov2-small",
        "dinov2_vitb14": "facebook/dinov2-base",
        "dinov2_vitl14": "facebook/dinov2-large",
        "dinov2_vitg14": "facebook/dinov2-giant",
    }
    return mapping.get(variant, "facebook/dinov2-small")
