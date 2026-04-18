"""Core data types for the sheep counting pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0
    class_id: int = 0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class FrameLog:
    frame_idx: int
    timestamp_s: float
    presence_score: float
    diff_score: float
    clf_score: float
    gate_active: bool
    ran_counter: bool
    counter_mode: str
    frame_count: int
    unique_total: int
    detector_latency_ms: float
    tracker_latency_ms: float
    total_latency_ms: float
    skip_reason: Optional[str] = None
