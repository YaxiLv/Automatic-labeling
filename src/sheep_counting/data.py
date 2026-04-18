"""Ground-truth loading utilities."""

from __future__ import annotations

from typing import Dict

import pandas as pd


# Expected CSV columns: frame_idx,has_sheep,count

def load_frame_gt(csv_path: str) -> Dict[int, dict]:
    df = pd.read_csv(csv_path)
    required = {"frame_idx", "has_sheep", "count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in GT CSV: {sorted(missing)}")

    out: Dict[int, dict] = {}
    for _, row in df.iterrows():
        idx = int(row["frame_idx"])
        out[idx] = {
            "has_sheep": int(row["has_sheep"]),
            "count": float(row["count"]),
        }
    return out
