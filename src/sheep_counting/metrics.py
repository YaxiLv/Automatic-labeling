"""Evaluation metrics for counting, gating and efficiency."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def count_metrics(y_true: List[float], y_pred: List[float]) -> Dict[str, float]:
    if len(y_true) == 0:
        return {"mae": 0.0, "rmse": 0.0, "mape": 0.0}
    yt = np.asarray(y_true, dtype=np.float32)
    yp = np.asarray(y_pred, dtype=np.float32)
    err = yp - yt
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err**2).mean()))
    denom = np.maximum(np.abs(yt), 1e-6)
    mape = float((np.abs(err) / denom).mean() * 100.0)
    return {"mae": mae, "rmse": rmse, "mape": mape}


def presence_metrics(gt_has: List[int], pred_has: List[int]) -> Dict[str, float]:
    if len(gt_has) == 0:
        return {
            "presence_precision": 0.0,
            "presence_recall": 0.0,
            "presence_f1": 0.0,
            "fn_presence_rate": 0.0,
        }

    g = np.asarray(gt_has, dtype=np.int32)
    p = np.asarray(pred_has, dtype=np.int32)
    tp = int(((g == 1) & (p == 1)).sum())
    fp = int(((g == 0) & (p == 1)).sum())
    fn = int(((g == 1) & (p == 0)).sum())
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * prec * rec, prec + rec)
    fn_rate = _safe_div(fn, int((g == 1).sum()))
    return {
        "presence_precision": prec,
        "presence_recall": rec,
        "presence_f1": f1,
        "fn_presence_rate": fn_rate,
    }


def mean_trigger_delay_frames(gt_has: List[int], pred_has: List[int]) -> float:
    if len(gt_has) == 0:
        return 0.0
    delays = []
    n = len(gt_has)
    i = 1
    while i < n:
        if gt_has[i - 1] == 0 and gt_has[i] == 1:
            j = i
            while j < n and pred_has[j] == 0:
                if gt_has[j] == 0:
                    break
                j += 1
            if j < n and gt_has[j] == 1 and pred_has[j] == 1:
                delays.append(j - i)
        i += 1
    return float(np.mean(delays)) if delays else 0.0
