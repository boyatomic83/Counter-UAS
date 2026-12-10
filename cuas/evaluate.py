"""Evaluation helpers: per-SNR metrics, ROC, calibration, stream-level alert metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             roc_auc_score, roc_curve)

from .alerts import run_alerts


def tpr_at_fpr(y, s, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(target_fpr, fpr, tpr))


def binary_metrics(y, s, threshold: float) -> dict:
    y = np.asarray(y)
    s = np.asarray(s)
    pred = s >= threshold
    pos, neg = y == 1, y == 0
    return dict(
        auc=float(roc_auc_score(y, s)),
        ap=float(average_precision_score(y, s)),
        tpr_at_1pct_fpr=tpr_at_fpr(y, s, 0.01),
        tpr_at_5pct_fpr=tpr_at_fpr(y, s, 0.05),
        tpr=float(pred[pos].mean()),
        fpr=float(pred[neg].mean()),
        accuracy=float((pred == pos).mean()),
        f1=float(f1_score(y, pred)),
        n_pos=int(pos.sum()), n_neg=int(neg.sum()),
    )


def roc_points(y, s, n: int = 120) -> dict:
    fpr, tpr, thr = roc_curve(y, s)
    # resample on a log-ish FPR grid so the low-FPR region (what operators care about) is dense
    grid = np.unique(np.concatenate([[0.0], np.geomspace(1e-4, 1, n)]))
    t = np.interp(grid, fpr, tpr)
    return dict(fpr=grid.round(5).tolist(), tpr=t.round(4).tolist())


def reliability(y, p, bins: int = 10) -> dict:
    y = np.asarray(y)
    p = np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        sel = idx == b
        if sel.sum() == 0:
            continue
        conf, acc = float(p[sel].mean()), float(y[sel].mean())
        ece += sel.mean() * abs(conf - acc)
        rows.append(dict(bin_lo=float(edges[b]), bin_hi=float(edges[b + 1]), confidence=conf,
                         observed=acc, count=int(sel.sum())))
    return dict(bins=rows, ece=float(ece), brier=float(brier_score_loss(y, p)))


def window_truth(times, passes, min_snr_track=None) -> np.ndarray:
    t = np.asarray(times)
    truth = np.zeros(len(t), bool)
    for p in passes:
        truth |= (t >= p["start"]) & (t <= p["end"])
    return truth


def stream_metrics(times, probs, passes, duration: float, threshold: float, n: int, m: int,
                   hop: float = 0.5) -> dict:
    """Pass-level detection rate, latency, and false alarms per hour of drone-free time."""
    alerts = run_alerts(times, probs, threshold, n, m)
    detected, latencies = 0, []
    for p in passes:
        hit = [a for a in alerts if a[1] >= p["start"] and a[0] <= p["end"]]
        if hit:
            detected += 1
            latencies.append(max(0.0, min(a[0] for a in hit) - p["start"]))
    false_alerts = [a for a in alerts
                    if not any(a[1] >= p["start"] and a[0] <= p["end"] for p in passes)]
    free_s = duration - sum(p["end"] - p["start"] for p in passes)
    truth = window_truth(times, passes)
    probs = np.asarray(probs)
    raw_fp = int(((probs >= threshold) & ~truth).sum())
    return dict(
        passes=len(passes), detected=detected,
        detection_rate=detected / max(len(passes), 1),
        mean_latency_s=float(np.mean(latencies)) if latencies else None,
        false_alerts=len(false_alerts),
        false_alerts_per_hour=len(false_alerts) / max(free_s, 1) * 3600,
        raw_window_fp_per_hour=raw_fp / max(free_s, 1) * 3600,
        window_tpr=float((probs[truth] >= threshold).mean()) if truth.any() else None,
        alerts=len(alerts),
    )
