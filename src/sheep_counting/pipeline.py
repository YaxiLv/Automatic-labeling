"""Main video pipeline and benchmark runner."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from .data import load_frame_gt
from .detectors import DetectorConfig, build_detector
from .metrics import count_metrics, mean_trigger_delay_frames, presence_metrics
from .presence_gate import GateConfig, HysteresisGate, MobileNetPresenceClassifier, PresenceScorer
from .scheduler import DensityScheduler, SchedulerConfig
from .trackers import SimpleIOUTracker
from .types import FrameLog
from .utils import dump_json, ensure_dir


def _probe_cuda_runtime() -> tuple[bool, int, str]:
    try:
        import torch
    except Exception as exc:
        return False, 0, f"PyTorch unavailable ({exc.__class__.__name__})"

    try:
        cuda_available = bool(torch.cuda.is_available())
        cuda_count = int(torch.cuda.device_count()) if cuda_available else 0
    except Exception as exc:
        return False, 0, f"CUDA probe failed ({exc.__class__.__name__})"

    if cuda_available and cuda_count > 0:
        return True, cuda_count, f"{cuda_count} CUDA device(s) available"
    return False, 0, "CUDA unavailable"


def _normalize_device(requested: Optional[str]) -> str:
    if requested is None:
        return "auto"
    text = str(requested).strip().lower()
    return text if text else "auto"


def _resolve_device(requested: Optional[str], component: str, cuda_available: bool, cuda_count: int) -> tuple[str, str]:
    normalized = _normalize_device(requested)

    if normalized == "auto":
        if cuda_available:
            return "cuda:0", f"[device] {component}: requested 'auto' -> using 'cuda:0'."
        return "cpu", f"[device] {component}: requested 'auto' -> CUDA unavailable, fallback to 'cpu'."

    if normalized == "cpu":
        return "cpu", f"[device] {component}: requested 'cpu' -> using 'cpu'."

    if normalized == "cuda":
        normalized = "cuda:0"

    if normalized.startswith("cuda:"):
        if not cuda_available:
            return "cpu", f"[device] {component}: requested '{normalized}' -> CUDA unavailable, fallback to 'cpu'."
        index_text = normalized.split(":", 1)[1]
        if not index_text.isdigit():
            return "cpu", f"[device] {component}: requested '{normalized}' is invalid, fallback to 'cpu'."
        index = int(index_text)
        if index < 0 or index >= cuda_count:
            return (
                "cpu",
                f"[device] {component}: requested '{normalized}' but only {cuda_count} CUDA device(s) detected, fallback to 'cpu'.",
            )
        return normalized, f"[device] {component}: requested '{normalized}' -> using '{normalized}'."

    return "cpu", f"[device] {component}: requested '{normalized}' is unsupported, fallback to 'cpu'."


@dataclass
class RunSummary:
    strategy: str
    total_frames: int
    detector_calls: int
    skipped_frames: int
    gate_active_frames: int
    avg_total_latency_ms: float
    avg_detector_latency_ms: float
    avg_tracker_latency_ms: float
    compute_saving_ratio: float
    unique_count: int


class PipelineRunner:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        cuda_available, cuda_count, cuda_status = _probe_cuda_runtime()
        print(f"[device] Runtime status: {cuda_status}.")

        p_cfg = cfg.get("presence", {})
        d_sparse_cfg = cfg.get("detectors", {}).get("sparse", {})
        d_dense_cfg = cfg.get("detectors", {}).get("dense", {})

        p_requested = p_cfg.get("device", "auto")
        d_sparse_requested = d_sparse_cfg.get("device", "auto")
        d_dense_requested = d_dense_cfg.get("device", "auto")

        p_device, p_message = _resolve_device(p_requested, "presence", cuda_available, cuda_count)
        d_sparse_device, d_sparse_message = _resolve_device(d_sparse_requested, "detectors.sparse", cuda_available, cuda_count)
        d_dense_device, d_dense_message = _resolve_device(d_dense_requested, "detectors.dense", cuda_available, cuda_count)
        print(p_message)
        print(d_sparse_message)
        print(d_dense_message)

        self.device_info = {
            "cuda_available": cuda_available,
            "cuda_device_count": cuda_count,
            "cuda_status": cuda_status,
            "presence": {"requested": str(p_requested), "resolved": p_device},
            "detectors": {
                "sparse": {"requested": str(d_sparse_requested), "resolved": d_sparse_device},
                "dense": {"requested": str(d_dense_requested), "resolved": d_dense_device},
            },
        }

        self.gate_cfg = GateConfig(
            diff_threshold=float(p_cfg.get("diff_threshold", 0.03)),
            alpha=float(p_cfg.get("alpha", 0.7)),
            enter_threshold=float(p_cfg.get("enter_threshold", 0.55)),
            exit_threshold=float(p_cfg.get("exit_threshold", 0.45)),
            enter_frames=int(p_cfg.get("enter_frames", 2)),
            exit_frames=int(p_cfg.get("exit_frames", 5)),
        )

        ckpt = p_cfg.get("classifier_ckpt", "")
        clf = MobileNetPresenceClassifier(checkpoint=ckpt or None, device=p_device)

        # Without a trained classifier, the gate runs in motion-only mode.
        # Use more permissive hysteresis defaults to avoid over-skipping at startup.
        if not clf.available:
            self.gate_cfg.enter_threshold = float(min(self.gate_cfg.enter_threshold, 0.25))
            self.gate_cfg.exit_threshold = float(min(self.gate_cfg.exit_threshold, 0.15))
            self.gate_cfg.enter_frames = int(min(self.gate_cfg.enter_frames, 1))

        self.scorer = PresenceScorer(self.gate_cfg, classifier=clf)
        self.gate = HysteresisGate(self.gate_cfg)

        self.det_sparse = build_detector(
            DetectorConfig(
                type=d_sparse_cfg.get("type", "yolo"),
                model=d_sparse_cfg.get("model", "yolov8s.pt"),
                conf=float(d_sparse_cfg.get("conf", 0.25)),
                imgsz=int(d_sparse_cfg.get("imgsz", 1280)),
                class_ids=d_sparse_cfg.get("class_ids", []),
                device=d_sparse_device,
            )
        )
        self.det_dense = build_detector(
            DetectorConfig(
                type=d_dense_cfg.get("type", "yolo"),
                model=d_dense_cfg.get("model", "yolov8s.pt"),
                conf=float(d_dense_cfg.get("conf", 0.15)),
                imgsz=int(d_dense_cfg.get("imgsz", 1536)),
                class_ids=d_dense_cfg.get("class_ids", []),
                device=d_dense_device,
            )
        )

        s_cfg = cfg.get("scheduler", {})
        self.scheduler = DensityScheduler(SchedulerConfig(density_threshold_obj_per_mp=float(s_cfg.get("density_threshold_obj_per_mp", 120))))

        t_cfg = cfg.get("tracking", {})
        self.tracker = SimpleIOUTracker(
            iou_threshold=float(t_cfg.get("iou_threshold", 0.3)),
            max_missed=int(t_cfg.get("max_missed", 10)),
        )

        self.stride = int(cfg.get("baselines", {}).get("stride", 5))

    def _should_run_counter(
        self,
        strategy: str,
        frame_idx: int,
        score: float,
        diff_score: float,
    ) -> tuple[bool, bool, str]:
        # returns (run_counter, gate_active, skip_reason)
        if strategy == "always":
            return True, True, ""

        if strategy == "fixed_stride":
            run = frame_idx % max(self.stride, 1) == 0
            return run, run, "stride_skip" if not run else ""

        if strategy == "diff_only":
            run = diff_score >= self.gate_cfg.diff_threshold
            return run, run, "low_motion_skip" if not run else ""

        # proposed: score + hysteresis gate
        active = self.gate.update(score)
        return active, active, "gate_off" if not active else ""

    def run(self, strategy: str, video_path: str, output_dir: str, gt_csv: Optional[str] = None) -> dict:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0

        frame_logs: List[FrameLog] = []
        gt = load_frame_gt(gt_csv) if gt_csv else {}

        frame_idx = 0
        detector_calls = 0
        gate_active_frames = 0

        last_count_for_density = 0
        total_det_ms = 0.0
        total_track_ms = 0.0
        total_ms = 0.0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            score, diff_score, clf_score = self.scorer.score(frame)
            run_counter, gate_active, skip_reason = self._should_run_counter(strategy, frame_idx, score, diff_score)

            if gate_active:
                gate_active_frames += 1

            mode = "none"
            frame_count = 0
            det_ms = 0.0
            trk_ms = 0.0

            if run_counter:
                mode = self.scheduler.choose_mode(last_count_for_density, frame.shape[1], frame.shape[0])
                detector = self.det_dense if mode == "dense" else self.det_sparse

                t_det = time.perf_counter()
                dets = detector.detect(frame)
                det_ms = (time.perf_counter() - t_det) * 1000.0

                t_trk = time.perf_counter()
                _, new_tracks = self.tracker.update(dets)
                trk_ms = (time.perf_counter() - t_trk) * 1000.0

                frame_count = len(dets)
                last_count_for_density = frame_count
                detector_calls += 1
            else:
                self.tracker.update([])
                frame_count = 0

            total_frame_ms = (time.perf_counter() - t0) * 1000.0
            total_det_ms += det_ms
            total_track_ms += trk_ms
            total_ms += total_frame_ms

            frame_logs.append(
                FrameLog(
                    frame_idx=frame_idx,
                    timestamp_s=frame_idx / fps,
                    presence_score=float(score),
                    diff_score=float(diff_score),
                    clf_score=float(clf_score),
                    gate_active=gate_active,
                    ran_counter=run_counter,
                    counter_mode=mode,
                    frame_count=int(frame_count),
                    unique_total=int(self.tracker.unique_count),
                    detector_latency_ms=det_ms,
                    tracker_latency_ms=trk_ms,
                    total_latency_ms=total_frame_ms,
                    skip_reason=skip_reason or None,
                )
            )

            frame_idx += 1

        cap.release()

        total_frames = len(frame_logs)
        skipped_frames = total_frames - detector_calls
        summary = RunSummary(
            strategy=strategy,
            total_frames=total_frames,
            detector_calls=detector_calls,
            skipped_frames=skipped_frames,
            gate_active_frames=gate_active_frames,
            avg_total_latency_ms=(total_ms / max(total_frames, 1)),
            avg_detector_latency_ms=(total_det_ms / max(detector_calls, 1)),
            avg_tracker_latency_ms=(total_track_ms / max(detector_calls, 1)),
            compute_saving_ratio=(1.0 - detector_calls / max(total_frames, 1)),
            unique_count=self.tracker.unique_count,
        )

        result = {
            "summary": summary.__dict__,
            "device_info": self.device_info,
            "metrics": {},
            "frames": [x.__dict__ for x in frame_logs],
        }

        if gt:
            gt_count = []
            pred_count = []
            gt_has = []
            pred_has = []
            for fl in frame_logs:
                if fl.frame_idx not in gt:
                    continue
                g = gt[fl.frame_idx]
                gt_count.append(float(g["count"]))
                pred_count.append(float(fl.frame_count))
                gt_has.append(int(g["has_sheep"]))
                pred_has.append(1 if fl.frame_count > 0 else 0)

            cm = count_metrics(gt_count, pred_count)
            pm = presence_metrics(gt_has, pred_has)
            pm["mean_trigger_delay_frames"] = mean_trigger_delay_frames(gt_has, pred_has)
            result["metrics"] = {**cm, **pm}

        out_dir = ensure_dir(output_dir)
        dump_json(result, out_dir / f"result_{strategy}.json")
        self._write_frame_csv(frame_logs, out_dir / f"frame_log_{strategy}.csv")
        return result

    @staticmethod
    def _write_frame_csv(logs: List[FrameLog], path: Path) -> None:
        if not logs:
            return
        fields = list(logs[0].__dict__.keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for x in logs:
                w.writerow(x.__dict__)


def run_pipeline(cfg: dict, strategy: str, video_path: str, output_dir: str, gt_csv: Optional[str] = None) -> dict:
    runner = PipelineRunner(cfg)
    return runner.run(strategy=strategy, video_path=video_path, output_dir=output_dir, gt_csv=gt_csv)


def run_benchmark(cfg: dict, video_path: str, output_dir: str, gt_csv: Optional[str] = None) -> dict:
    out = {}
    for strategy in ["always", "fixed_stride", "diff_only", "proposed"]:
        out[strategy] = run_pipeline(cfg, strategy=strategy, video_path=video_path, output_dir=output_dir, gt_csv=gt_csv)
    compact = {k: {"summary": v["summary"], "metrics": v.get("metrics", {})} for k, v in out.items()}
    dump_json(compact, Path(output_dir) / "benchmark_summary.json")
    return out

