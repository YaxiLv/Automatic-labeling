"""Tracking and cross-frame de-duplication."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .types import BBox


def iou(a: BBox, b: BBox) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    bbox: BBox
    missed: int = 0


class SimpleIOUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 10) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self.tracks: Dict[int, Track] = {}
        self.unique_count = 0

    def update(self, detections: List[BBox]) -> Tuple[int, int]:
        """Return (frame_track_count, newly_created_tracks)."""
        matched_track_ids = set()
        matched_det_idx = set()

        # Greedy matching by IoU.
        candidates = []
        for tid, trk in self.tracks.items():
            for di, det in enumerate(detections):
                candidates.append((iou(trk.bbox, det), tid, di))
        candidates.sort(reverse=True, key=lambda x: x[0])

        for score, tid, di in candidates:
            if score < self.iou_threshold:
                break
            if tid in matched_track_ids or di in matched_det_idx:
                continue
            self.tracks[tid].bbox = detections[di]
            self.tracks[tid].missed = 0
            matched_track_ids.add(tid)
            matched_det_idx.add(di)

        # Increment missed for unmatched tracks.
        for tid in list(self.tracks.keys()):
            if tid not in matched_track_ids:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    self.tracks.pop(tid, None)

        # Create tracks for unmatched detections.
        new_tracks = 0
        for di, det in enumerate(detections):
            if di in matched_det_idx:
                continue
            tid = self._next_id
            self._next_id += 1
            self.tracks[tid] = Track(track_id=tid, bbox=det, missed=0)
            new_tracks += 1

        self.unique_count += new_tracks
        active_count = len(self.tracks)
        return active_count, new_tracks
