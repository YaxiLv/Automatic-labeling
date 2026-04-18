from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from sheep_counting.data import load_frame_gt
from sheep_counting.metrics import count_metrics, mean_trigger_delay_frames, presence_metrics
from sheep_counting.pipeline import run_pipeline
from sheep_counting.utils import dump_json, ensure_dir, load_yaml


FRAME_COLUMNS = [
    "frame_idx",
    "timestamp_s",
    "pred_count",
    "pred_has_sheep",
    "video_name",
    "strategy",
]

SECOND_COLUMNS = [
    "second_idx",
    "start_s",
    "end_s",
    "pred_has_sheep",
    "pred_count_max",
    "frames_in_second",
    "video_name",
]

EVAL_FRAME_COLUMNS = [
    "frame_idx",
    "timestamp_s",
    "gt_has_sheep",
    "gt_count",
    "pred_has_sheep",
    "pred_count",
    "video_name",
    "strategy",
]


def _parse_class_ids(text: str) -> List[int]:
    value = (text or "").strip()
    if not value:
        return []

    out: List[int] = []
    for part in value.split(","):
        token = part.strip()
        if not token:
            continue
        out.append(int(token))

    deduped = sorted(set(out))
    return deduped


def _apply_class_ids_override(cfg: dict, class_ids: List[int]) -> None:
    detectors = cfg.setdefault("detectors", {})
    detectors.setdefault("sparse", {})["class_ids"] = list(class_ids)
    detectors.setdefault("dense", {})["class_ids"] = list(class_ids)


def _build_frame_pred_df(frames: List[Dict], video_name: str, strategy: str) -> pd.DataFrame:
    rows = []
    for frame in frames:
        pred_count = int(frame.get("frame_count", 0))
        rows.append(
            {
                "frame_idx": int(frame.get("frame_idx", 0)),
                "timestamp_s": float(frame.get("timestamp_s", 0.0)),
                "pred_count": pred_count,
                "pred_has_sheep": 1 if pred_count > 0 else 0,
                "video_name": video_name,
                "strategy": strategy,
            }
        )
    return pd.DataFrame(rows, columns=FRAME_COLUMNS)


def _build_second_pred_df(frame_df: pd.DataFrame, video_name: str) -> pd.DataFrame:
    if frame_df.empty:
        return pd.DataFrame(columns=SECOND_COLUMNS)

    temp = frame_df.copy()
    temp["second_idx"] = temp["timestamp_s"].astype(float).astype(int)

    grouped = (
        temp.groupby("second_idx", as_index=False)
        .agg(
            pred_has_sheep=("pred_has_sheep", "max"),
            pred_count_max=("pred_count", "max"),
            frames_in_second=("frame_idx", "count"),
        )
        .sort_values("second_idx")
    )

    grouped["start_s"] = grouped["second_idx"].astype(float)
    grouped["end_s"] = grouped["start_s"] + 1.0
    grouped["video_name"] = video_name

    grouped["pred_has_sheep"] = grouped["pred_has_sheep"].astype(int)
    grouped["pred_count_max"] = grouped["pred_count_max"].astype(int)
    grouped["frames_in_second"] = grouped["frames_in_second"].astype(int)

    return grouped[SECOND_COLUMNS]


def _build_eval_frame_df(frame_df: pd.DataFrame, gt: Dict[int, dict], video_name: str, strategy: str) -> pd.DataFrame:
    if frame_df.empty:
        return pd.DataFrame(columns=EVAL_FRAME_COLUMNS)

    rows = []
    for row in frame_df.itertuples(index=False):
        frame_idx = int(row.frame_idx)
        if frame_idx not in gt:
            continue
        gt_item = gt[frame_idx]
        rows.append(
            {
                "frame_idx": frame_idx,
                "timestamp_s": float(row.timestamp_s),
                "gt_has_sheep": int(gt_item["has_sheep"]),
                "gt_count": float(gt_item["count"]),
                "pred_has_sheep": int(row.pred_has_sheep),
                "pred_count": float(row.pred_count),
                "video_name": video_name,
                "strategy": strategy,
            }
        )

    return pd.DataFrame(rows, columns=EVAL_FRAME_COLUMNS)


def _compute_eval_metrics(eval_df: pd.DataFrame) -> Dict[str, float]:
    if eval_df.empty:
        gt_count: List[float] = []
        pred_count: List[float] = []
        gt_has: List[int] = []
        pred_has: List[int] = []
    else:
        gt_count = eval_df["gt_count"].astype(float).tolist()
        pred_count = eval_df["pred_count"].astype(float).tolist()
        gt_has = eval_df["gt_has_sheep"].astype(int).tolist()
        pred_has = eval_df["pred_has_sheep"].astype(int).tolist()

    metrics: Dict[str, float] = {}
    metrics.update(count_metrics(gt_count, pred_count))
    metrics.update(presence_metrics(gt_has, pred_has))
    metrics["mean_trigger_delay_frames"] = mean_trigger_delay_frames(gt_has, pred_has)
    metrics["aligned_frames"] = int(len(eval_df))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto label sheep presence from a video and export CSV files.")
    parser.add_argument("--video", required=True, help="Input experiment video path")
    parser.add_argument("--config", default="configs/default.yaml", help="Pipeline config path")
    parser.add_argument("--output", default="outputs/auto_label", help="Output directory")
    parser.add_argument("--class-ids", default="18", help="Comma-separated class IDs, default 18 for COCO sheep")
    parser.add_argument("--gt", default="", help="Optional GT CSV: frame_idx,has_sheep,count")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    class_ids = _parse_class_ids(args.class_ids)
    _apply_class_ids_override(cfg, class_ids)

    output_dir = ensure_dir(args.output)
    strategy = "always"
    video_name = Path(args.video).name

    result = run_pipeline(
        cfg,
        strategy=strategy,
        video_path=args.video,
        output_dir=str(output_dir),
        gt_csv=None,
    )

    frame_df = _build_frame_pred_df(result.get("frames", []), video_name=video_name, strategy=strategy)
    second_df = _build_second_pred_df(frame_df, video_name=video_name)

    frame_out = output_dir / "presence_pred_frame.csv"
    second_out = output_dir / "presence_pred_second.csv"
    frame_df.to_csv(frame_out, index=False)
    second_df.to_csv(second_out, index=False)

    print(f"Saved frame-level predictions: {frame_out} (rows={len(frame_df)})")
    print(f"Saved second-level predictions: {second_out} (rows={len(second_df)})")

    if args.gt:
        gt = load_frame_gt(args.gt)
        eval_df = _build_eval_frame_df(frame_df, gt=gt, video_name=video_name, strategy=strategy)
        eval_metrics = _compute_eval_metrics(eval_df)

        eval_frame_out = output_dir / "presence_eval_frame.csv"
        eval_metrics_out = output_dir / "presence_eval_metrics.json"

        eval_df.to_csv(eval_frame_out, index=False)
        dump_json(
            {
                "video_name": video_name,
                "strategy": strategy,
                "class_ids": class_ids,
                "metrics": eval_metrics,
            },
            eval_metrics_out,
        )

        print(f"Saved frame-aligned evaluation: {eval_frame_out} (rows={len(eval_df)})")
        print(f"Saved evaluation metrics: {eval_metrics_out}")
    else:
        print("GT CSV not provided, skipped evaluation outputs.")


if __name__ == "__main__":
    main()
