"""Dynamic scheduler for sparse/dense counter switching."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SchedulerConfig:
    density_threshold_obj_per_mp: float = 120.0


class DensityScheduler:
    def __init__(self, cfg: SchedulerConfig) -> None:
        self.cfg = cfg

    def choose_mode(self, estimated_count: int, frame_width: int, frame_height: int) -> str:
        mp = max((frame_width * frame_height) / 1_000_000.0, 1e-6)
        density = estimated_count / mp
        return "dense" if density >= self.cfg.density_threshold_obj_per_mp else "sparse"
