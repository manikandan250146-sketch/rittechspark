from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import BACKEND_ROOT, logger, settings
from app.schemas.models import DetectionRecord


DISASTER_WORLD_CLASSES = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "boat",
    "building",
    "house",
    "road",
    "bridge",
    "debris",
]

CATEGORY_MAP: Dict[str, str] = {
    "person": "person",
    "car": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "motorcycle": "vehicle",
    "bicycle": "vehicle",
    "boat": "vehicle",
    "building": "building",
    "house": "building",
    "road": "road",
    "bridge": "bridge",
    "debris": "debris",
}


class VisionDetector:
    """
    Thread-safe wrapper around Ultralytics YOLO / YOLO-World object detection
    with automatic fallback to standard YOLOv8n if open-vocabulary weights are unavailable.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._model_name: str = ""
        self._device: str = "cpu"

    def _load_model(self) -> Tuple[object, str]:
        if self._model is not None:
            return self._model, self._model_name

        import torch
        from ultralytics import YOLO

        self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        def _resolve_weights(name: str) -> str:
            p = Path(name)
            if p.exists():
                return str(p)
            candidate = BACKEND_ROOT / name
            return str(candidate) if candidate.exists() else name

        primary = _resolve_weights(settings.yolo_model_primary)
        fallback = _resolve_weights(settings.yolo_model_fallback)

        # Try primary model (YOLO-World or custom weights)
        try:
            if "world" in primary.lower():
                from ultralytics import YOLOWorld

                model = YOLOWorld(primary)
                model.set_classes(DISASTER_WORLD_CLASSES)
                self._model = model
                self._model_name = f"{primary} ({self._device}, open-vocab)"
                logger.info("Loaded primary open-vocab detector: %s", self._model_name)
                return self._model, self._model_name
            else:
                model = YOLO(primary)
                self._model = model
                self._model_name = f"{primary} ({self._device})"
                logger.info("Loaded primary detector: %s", self._model_name)
                return self._model, self._model_name
        except Exception as exc:
            logger.warning("Primary model %s failed (%s); falling back to %s", primary, exc, fallback)

        model = YOLO(fallback)
        self._model = model
        self._model_name = f"{fallback} ({self._device}, COCO fallback)"
        logger.info("Loaded fallback detector: %s", self._model_name)
        return self._model, self._model_name

    @property
    def model_name(self) -> str:
        _, name = self._load_model()
        return name

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        job_id: str,
        *,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        flood_mask: Optional[np.ndarray] = None,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        track: bool = False,
    ) -> Tuple[List[DetectionRecord], str]:
        conf = conf_threshold if conf_threshold is not None else settings.yolo_confidence_threshold
        iou = iou_threshold if iou_threshold is not None else settings.yolo_iou_threshold

        with self._lock:
            model, model_label = self._load_model()
            if track:
                results = model.track(
                    frame_bgr,
                    conf=conf,
                    iou=iou,
                    persist=True,
                    verbose=False,
                    device=self._device,
                )
            else:
                results = model.predict(
                    frame_bgr,
                    conf=conf,
                    iou=iou,
                    verbose=False,
                    device=self._device,
                )

        dilated_flood: Optional[np.ndarray] = None
        if flood_mask is not None and np.any(flood_mask > 0):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            dilated_flood = cv2.dilate(flood_mask, kernel, iterations=1)

        records: List[DetectionRecord] = []
        if not results:
            return records, model_label

        res = results[0]
        names = res.names or {}
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return records, model_label

        h, w = frame_bgr.shape[:2]
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].tolist()
            cls_id = int(boxes.cls[i].item())
            score = float(boxes.conf[i].item())
            raw_name = str(names.get(cls_id, f"class_{cls_id}")).lower()
            category = CATEGORY_MAP.get(raw_name, "other")

            # Filter out irrelevant COCO household items if COCO fallback is active
            if category == "other" and raw_name not in {
                "traffic light",
                "fire hydrant",
                "stop sign",
                "bench",
                "backpack",
                "umbrella",
            }:
                continue

            x1 = max(0.0, min(float(w), xyxy[0]))
            y1 = max(0.0, min(float(h), xyxy[1]))
            x2 = max(0.0, min(float(w), xyxy[2]))
            y2 = max(0.0, min(float(h), xyxy[3]))

            track_id: Optional[int] = None
            if boxes.id is not None and i < len(boxes.id):
                try:
                    track_id = int(boxes.id[i].item())
                except Exception:
                    track_id = None

            near_flood = False
            if dilated_flood is not None:
                ix1, iy1, ix2, iy2 = int(x1), int(y1), max(int(x1) + 1, int(x2)), max(int(y1) + 1, int(y2))
                roi = dilated_flood[iy1:iy2, ix1:ix2]
                if roi.size > 0 and (np.count_nonzero(roi) / float(roi.size)) >= 0.08:
                    near_flood = True

            records.append(
                DetectionRecord(
                    id=f"det-{uuid.uuid4().hex[:10]}",
                    job_id=job_id,
                    frame_index=frame_index,
                    timestamp_sec=round(timestamp_sec, 2),
                    track_id=track_id,
                    class_name=raw_name,
                    category=category,  # type: ignore[arg-type]
                    confidence=round(score, 3),
                    bbox=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    near_floodwater=near_flood,
                    verification_status="candidate_detection",
                )
            )

        return records, model_label


def draw_annotated_frame(
    overlay_bgr: np.ndarray,
    detections: List[DetectionRecord],
    flood_coverage_pct: float,
    frame_label: str,
) -> np.ndarray:
    """Render clean GIS/command-center bounding boxes and telemetry HUD on a frame."""
    canvas = overlay_bgr.copy()
    h, w = canvas.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        if det.category == "person" and det.near_floodwater:
            color = (68, 68, 239)  # Red critical
        elif det.near_floodwater or det.category == "debris":
            color = (11, 158, 245)  # Amber warning
        elif det.category in ("building", "road", "bridge"):
            color = (246, 198, 56)  # Electric blue-cyan
        else:
            color = (129, 185, 16)  # Green clear/nominal

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        tag_parts = [det.class_name.upper()]
        if det.track_id is not None:
            tag_parts.append(f"#{det.track_id}")
        tag_parts.append(f"{int(det.confidence * 100)}%")
        if det.near_floodwater:
            tag_parts.append("FLOOD-PROX")
        label = " ".join(tag_parts)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty1 = max(24, y1 - th - 8)
        cv2.rectangle(canvas, (x1, ty1), (min(w, x1 + tw + 10), ty1 + th + 6), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 5, ty1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (10, 15, 28),
            1,
            cv2.LINE_AA,
        )

    # Top telemetry bar
    cv2.rectangle(canvas, (0, 0), (w, 30), (10, 18, 36), -1)
    hud = f"FLOODGUARD AI | {frame_label} | Detections: {len(detections)} | Flood Area: {flood_coverage_pct:.1f}%"
    cv2.putText(
        canvas,
        hud,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (226, 238, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


detector_singleton = VisionDetector()
