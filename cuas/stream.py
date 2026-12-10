"""Run the trained bundle over a continuous recording, window by window."""
from __future__ import annotations

import base64

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .config import HOP, SR, WIN
from .features import display_melspec, extract_features


def frame_stream(audio: np.ndarray, hop: int = HOP):
    frames = sliding_window_view(audio, WIN)[::hop]
    times = (np.arange(len(frames)) * hop + WIN / 2) / SR     # window centre (s)
    return np.ascontiguousarray(frames), times


def analyze_stream(audio: np.ndarray, bundle, hop: int = HOP) -> dict:
    frames, times = frame_stream(audio, hop)
    F = extract_features(frames)
    out = bundle.infer(F)
    out["anomaly"] = bundle.baseline.run(F, gate=out["p_drone"] >= bundle.threshold)
    level = 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return dict(times=times, level_db=level, spec_db=display_melspec(frames), **out)


def export_replay(meta: dict, res: dict) -> dict:
    """Compact JSON payload the dashboard simulator replays (spectrogram as uint8 base64)."""
    t = res["times"]
    snr = meta["snr_track"][np.clip((t * SR).astype(int), 0, len(meta["snr_track"]) - 1)]
    spec = res["spec_db"]
    lo, hi = np.percentile(spec, 2), np.percentile(spec, 99.5)
    q = np.clip((spec - lo) / (hi - lo + 1e-9) * 255, 0, 255).astype(np.uint8)
    return dict(
        key=meta["key"], title=meta["title"], sensor=meta["sensor"], duration=meta["duration"],
        hop_s=float(t[1] - t[0]) if len(t) > 1 else 0.5,
        passes=meta["passes"],
        background=[dict(t=round(float(a), 2), category=c) for a, c in meta["background"]],
        windows=dict(
            t=np.round(t, 2).tolist(),
            p=np.round(res["p_drone"], 4).tolist(),
            p_mambo=np.round(res["p_mambo"], 3).tolist(),
            anomaly=np.round(res["anomaly"], 3).tolist(),
            level_db=np.round(res["level_db"], 1).tolist(),
            snr_truth=[None if not np.isfinite(v) else round(float(v), 1) for v in snr],
        ),
        spec=dict(shape=list(q.shape), lo_db=float(lo), hi_db=float(hi),
                  b64=base64.b64encode(q.tobytes()).decode()),
    )
