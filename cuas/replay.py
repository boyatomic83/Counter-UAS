"""Sensor emulator: run the trained model over a WAV file (or a replay JSON) and stream
the per-window detections to the backend's ingest API, like a field sensor would.

    python -m cuas.replay --wav recording.wav --sensor WEST-MAST --url http://localhost:8000
    python -m cuas.replay --json reports/replays/urban_gate.json --sensor TEST-1 --speed 4
"""
from __future__ import annotations

import argparse
import base64
import json
import time

import httpx
import numpy as np


def _post(client, url, windows):
    r = client.post(f"{url}/api/ingest", json=dict(windows=windows), timeout=10)
    r.raise_for_status()


def from_wav(path, sensor, model_path):
    from .data import load_audio
    from .models import ModelBundle
    from .stream import analyze_stream
    b = ModelBundle.load(model_path)
    res = analyze_stream(load_audio(path), b)
    spec = res["spec_db"]
    lo, hi = np.percentile(spec, 2), np.percentile(spec, 99.5)
    q = np.clip((spec - lo) / (hi - lo + 1e-9) * 255, 0, 255).astype(np.uint8)
    for i, t in enumerate(res["times"]):
        yield dict(sensor_id=sensor, stream_t=float(t), p_drone=float(res["p_drone"][i]),
                   p_mambo=float(res["p_mambo"][i]), anomaly=float(res["anomaly"][i]),
                   level_db=float(res["level_db"][i]), spec=q[i].ravel().tolist())


def from_json(path, sensor):
    r = json.load(open(path))
    raw = np.frombuffer(base64.b64decode(r["spec"]["b64"]), np.uint8).reshape(r["spec"]["shape"])
    W = r["windows"]
    for i, t in enumerate(W["t"]):
        yield dict(sensor_id=sensor, stream_t=t, p_drone=W["p"][i], p_mambo=W["p_mambo"][i],
                   anomaly=W["anomaly"][i], level_db=W["level_db"][i], spec=raw[i].ravel().tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--wav")
    src.add_argument("--json")
    ap.add_argument("--sensor", default="FIELD-1")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="models/cuas_bundle.joblib")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    a = ap.parse_args()
    gen = from_wav(a.wav, a.sensor, a.model) if a.wav else from_json(a.json, a.sensor)
    hop = 0.5
    with httpx.Client() as c:
        for k, w in enumerate(gen):
            _post(c, a.url.rstrip("/"), [w])
            if k % 20 == 0:
                print(f"t={w['stream_t']:7.1f}s  p_drone={w['p_drone']:.2f}", flush=True)
            time.sleep(hop / a.speed)


if __name__ == "__main__":
    main()
