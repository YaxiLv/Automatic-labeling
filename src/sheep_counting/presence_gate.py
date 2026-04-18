"""Presence gate: frame differencing + optional lightweight classifier + hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


class MobileNetPresenceClassifier:
    """Optional MobileNetV3 binary classifier for has_sheep prediction."""

    def __init__(self, checkpoint: str | None = None, image_size: int = 224, device: str = "cpu") -> None:
        self.available = False
        self.image_size = image_size
        self.device = device
        self._model = None
        self._transforms = None

        if not checkpoint:
            return
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            return

        try:
            import torch
            import torchvision.transforms as T
            from torchvision.models import mobilenet_v3_small
        except Exception:
            return

        model = mobilenet_v3_small(weights=None)
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, 1)

        state = torch.load(str(ckpt_path), map_location=device)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=False)
        model.eval().to(device)

        self._model = model
        self._transforms = T.Compose(
            [
                T.ToPILImage(),
                T.Resize((image_size, image_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.available = True

    def predict_prob(self, frame_bgr: np.ndarray) -> float:
        if not self.available:
            return 0.0
        import torch

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        x = self._transforms(frame_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logit = self._model(x).squeeze().item()
        return float(_sigmoid(logit))


@dataclass
class GateConfig:
    diff_threshold: float = 0.03
    alpha: float = 0.7
    enter_threshold: float = 0.55
    exit_threshold: float = 0.45
    enter_frames: int = 2
    exit_frames: int = 5


class PresenceScorer:
    def __init__(self, cfg: GateConfig, classifier: Optional[MobileNetPresenceClassifier] = None) -> None:
        self.cfg = cfg
        self.classifier = classifier
        self.prev_gray: Optional[np.ndarray] = None

    def score(self, frame_bgr: np.ndarray) -> Tuple[float, float, float]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None:
            diff_score = 0.0
        else:
            diff = cv2.absdiff(gray, self.prev_gray)
            diff_score = float(diff.mean() / 255.0)

        self.prev_gray = gray
        clf_score = 0.0
        if self.classifier is not None and self.classifier.available:
            clf_score = self.classifier.predict_prob(frame_bgr)

        if self.classifier is not None and self.classifier.available:
            score = self.cfg.alpha * clf_score + (1.0 - self.cfg.alpha) * min(1.0, diff_score / max(self.cfg.diff_threshold, 1e-6))
        else:
            score = min(1.0, diff_score / max(self.cfg.diff_threshold, 1e-6))

        return float(score), float(diff_score), float(clf_score)


class HysteresisGate:
    """State machine with enter/exit thresholds and minimum persistence."""

    def __init__(self, cfg: GateConfig) -> None:
        self.cfg = cfg
        self.active = False
        self._enter_counter = 0
        self._exit_counter = 0

    def update(self, score: float) -> bool:
        if not self.active:
            if score >= self.cfg.enter_threshold:
                self._enter_counter += 1
            else:
                self._enter_counter = 0
            if self._enter_counter >= self.cfg.enter_frames:
                self.active = True
                self._enter_counter = 0
                self._exit_counter = 0
        else:
            if score <= self.cfg.exit_threshold:
                self._exit_counter += 1
            else:
                self._exit_counter = 0
            if self._exit_counter >= self.cfg.exit_frames:
                self.active = False
                self._exit_counter = 0
                self._enter_counter = 0
        return self.active
