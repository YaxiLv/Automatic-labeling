"""Detector wrappers: YOLO (preferred) with OpenCV fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from .types import BBox


@dataclass
class DetectorConfig:
    type: str = "yolo"
    model: str = "yolov8s.pt"
    conf: float = 0.25
    imgsz: int = 1280
    class_ids: Optional[list[int]] = None
    device: str = "cpu"


class BaseDetector:
    def detect(self, frame_bgr: np.ndarray) -> List[BBox]:
        raise NotImplementedError


class YOLODetector(BaseDetector):
    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.model = None
        try:
            from ultralytics import YOLO

            self.model = YOLO(cfg.model)
        except Exception:
            self.model = None

    def detect(self, frame_bgr: np.ndarray) -> List[BBox]:
        if self.model is None:
            return []

        results = self.model.predict(
            source=frame_bgr,
            conf=self.cfg.conf,
            imgsz=self.cfg.imgsz,
            device=self.cfg.device,
            verbose=False,
        )

        out: List[BBox] = []
        if not results:
            return out
        r0 = results[0]
        if r0.boxes is None:
            return out

        xyxy = r0.boxes.xyxy.cpu().numpy()
        conf = r0.boxes.conf.cpu().numpy()
        cls = r0.boxes.cls.cpu().numpy().astype(int)

        allowed = set(self.cfg.class_ids or [])
        use_filter = len(allowed) > 0

        for i in range(len(xyxy)):
            class_id = int(cls[i])
            if use_filter and class_id not in allowed:
                continue
            x1, y1, x2, y2 = map(float, xyxy[i])
            out.append(BBox(x1=x1, y1=y1, x2=x2, y2=y2, score=float(conf[i]), class_id=class_id))
        return out


class CVBlobDetector(BaseDetector):
    """Fallback detector for environments without YOLO dependencies.

    It detects bright blobs with morphology and contour filtering.
    """

    def __init__(self, min_area: int = 40, max_area: int = 4000) -> None:
        self.min_area = min_area
        self.max_area = max_area

    def detect(self, frame_bgr: np.ndarray) -> List[BBox]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 0, 140], dtype=np.uint8)
        upper = np.array([180, 90, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: List[BBox] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append(BBox(float(x), float(y), float(x + w), float(y + h), score=0.5, class_id=0))
        return boxes


def build_detector(cfg: DetectorConfig) -> BaseDetector:
    if cfg.type.lower() == "yolo":
        det = YOLODetector(cfg)
        if det.model is not None:
            return det
    return CVBlobDetector()
