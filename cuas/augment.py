"""Noise injection at controlled SNR and synthetic perimeter scenarios."""
from __future__ import annotations

import numpy as np
import scipy.fft

from .config import SR, WIN
from .data import NoiseBank

EPS = 1e-12


def power(x: np.ndarray, axis=-1) -> np.ndarray:
    return np.mean(np.square(x, dtype=np.float64), axis=axis)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise via spectral shaping (scipy.fft), unit RMS."""
    w = rng.standard_normal(n)
    W = scipy.fft.rfft(w)
    f = np.arange(W.size, dtype=np.float64)
    f[0] = 1.0
    x = scipy.fft.irfft(W / np.sqrt(f), n=n)
    return (x / (np.sqrt(np.mean(x ** 2)) + EPS)).astype(np.float32)


def _noise_segment(clip: np.ndarray, n: int, rng: np.random.Generator, tries: int = 6) -> np.ndarray:
    """Random n-sample segment from a noise clip, preferring segments with real content."""
    if len(clip) <= n:
        return np.tile(clip, int(np.ceil(n / max(len(clip), 1))))[:n]
    best, best_p = None, -1.0
    ref = power(clip)
    for _ in range(tries):
        s = int(rng.integers(0, len(clip) - n))
        seg = clip[s:s + n]
        p = power(seg)
        if p > 0.25 * ref:
            return seg
        if p > best_p:
            best, best_p = seg, p
    return best


def mix_at_snr(clean: np.ndarray, snr_db, bank: NoiseBank, split: str,
               rng: np.random.Generator, categories=None, floor_db: float = 45.0,
               return_cats: bool = False):
    """Corrupt each window in `clean` (N, WIN) with background noise at `snr_db`.

    snr_db: scalar, array of length N, or None (clean; only a -45 dB sensor floor is added).
    SNR is defined on window power: 10*log10(P_signal / P_noise). For near-silent
    windows the noise is added at a random absolute level instead.
    """
    clean = np.atleast_2d(clean).astype(np.float32)
    N = len(clean)
    snrs = np.full(N, np.nan) if snr_db is None else np.broadcast_to(np.asarray(snr_db, float), (N,))
    out = np.empty_like(clean)
    cats = []
    for i in range(N):
        x = clean[i]
        ps = power(x)
        y = x.copy()
        if not np.isnan(snrs[i]):
            clip, cat = bank.pick(split, rng, categories)
            nz = _noise_segment(clip, WIN, rng)
            pn = power(nz) + EPS
            if ps < 1e-8:                       # silent clip: noise at a random level
                target = 10 ** (rng.uniform(-50, -20) / 10)
            else:
                target = ps / (10 ** (snrs[i] / 10))
            y = y + nz * np.sqrt(target / pn)
            cats.append(cat)
        else:
            cats.append(None)
        ref = max(power(y), 1e-10)
        y = y + pink_noise(WIN, rng) * np.sqrt(ref / 10 ** (floor_db / 10))
        peak = np.abs(y).max() + EPS
        out[i] = y * (0.5 / peak) if peak > 0 else y
    return (out, cats) if return_cats else out


def channel_augment(X: np.ndarray, rng: np.random.Generator, p: float = 0.5) -> np.ndarray:
    """Random microphone / channel colouring so the model cannot key on one recording
    chain's frequency response: extra high-pass (100-400 Hz), low-pass (3-7.5 kHz) and a
    gentle spectral tilt, each applied independently per window."""
    import scipy.signal as ss
    X = np.array(X, dtype=np.float32, copy=True)
    for i in range(len(X)):
        x = X[i]
        if rng.random() < p:
            fc = float(np.exp(rng.uniform(np.log(100), np.log(400))))
            x = ss.sosfilt(ss.butter(2, fc, "highpass", fs=SR, output="sos"), x)
        if rng.random() < p:
            fc = float(rng.uniform(3000, 7500))
            x = ss.sosfilt(ss.butter(2, fc, "lowpass", fs=SR, output="sos"), x)
        if rng.random() < p:                         # tilt: blend with first difference
            a = rng.uniform(-0.5, 0.5)
            x = x + a * np.diff(x, prepend=x[0]) * 4
        X[i] = x / (np.abs(x).max() + EPS) * 0.5
    return X


# --------------------------------------------------------------------------- #
# Scenario streams (for alert-logic evaluation and the dashboard replay)
# --------------------------------------------------------------------------- #
SCENARIOS = {
    "quiet_perimeter": dict(
        title="Quiet perimeter (rural, night)", sensor="NORTH-FENCE",
        categories=["crickets", "insects", "wind", "rain", "crow", "dog", "chirping_birds", "water_drops"],
        passes=[(60, 120, 12.0), (230, 300, 4.0), (420, 470, -3.0)], duration=540),
    "urban_gate": dict(
        title="Urban gate (traffic & sirens)", sensor="EAST-GATE",
        categories=["engine", "car_horn", "siren", "train", "footsteps", "church_bells", "dog", "airplane"],
        passes=[(80, 140, 6.0), (260, 320, -2.0), (430, 490, -9.0)], duration=540),
    "industrial_yard": dict(
        title="Industrial yard (hard confusers)", sensor="SOUTH-YARD",
        categories=["helicopter", "chainsaw", "hand_saw", "vacuum_cleaner", "washing_machine", "engine", "airplane"],
        passes=[(90, 150, 2.0), (260, 320, -5.0), (430, 490, -10.0)], duration=540),
}


def _crossfade_concat(chunks, fade: int) -> np.ndarray:
    out = chunks[0].astype(np.float32)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    for c in chunks[1:]:
        c = c.astype(np.float32)
        out[-fade:] = out[-fade:] * (1 - ramp) + c[:fade] * ramp
        out = np.concatenate([out, c[fade:]])
    return out


def snr_profile(t: np.ndarray, start: float, end: float, peak: float, edge: float = -25.0) -> np.ndarray:
    """Approach -> closest point -> depart: SNR (dB) along a pass, quadratic in dB."""
    mid, half = (start + end) / 2, (end - start) / 2
    u = np.clip(np.abs(t - mid) / half, 0, 1)
    return peak - (peak - edge) * u ** 2


def make_scenario(key: str, drone_windows: np.ndarray, drone_types: np.ndarray,
                  bank: NoiseBank, rng: np.random.Generator, split: str = "test"):
    """Synthesise a continuous recording with drone passes over cluttered background.

    Returns (audio, meta) where meta holds pass intervals, the per-sample SNR track and
    the background category timeline (ground truth for the replay)."""
    cfg = SCENARIOS[key]
    n = int(cfg["duration"] * SR)
    fade = int(0.25 * SR)

    # background bed: chained clutter clips with level jitter + pink sensor floor
    chunks, timeline, pos = [], [], 0
    while pos < n + fade:
        clip, cat = bank.pick(split, rng, cfg["categories"])
        clip = clip / (np.sqrt(power(clip)) + EPS) * 10 ** (rng.uniform(-8, 4) / 20)
        chunks.append(clip)
        timeline.append((pos / SR, cat))
        pos += len(clip) - fade
    bg = _crossfade_concat(chunks, fade)[:n]
    bg = bg + pink_noise(n, rng) * 10 ** (-24 / 20)

    # running background power (1 s smoothing) defines the local SNR reference
    k = SR
    c = np.concatenate([[0.0], np.cumsum(bg.astype(np.float64) ** 2)])
    idx = np.arange(n)
    lo_i, hi_i = np.clip(idx - k // 2, 0, n), np.clip(idx + k // 2, 0, n)
    bg_pow = (c[hi_i] - c[lo_i]) / np.maximum(hi_i - lo_i, 1) + 1e-10

    t = np.arange(n) / SR
    drone = np.zeros(n, np.float32)
    snr_track = np.full(n, -np.inf, np.float32)
    passes = []
    for (s, e, peak) in cfg["passes"]:
        dtype = str(rng.choice(["bebop", "mambo"]))
        pool = np.where(drone_types == dtype)[0]
        if len(pool) == 0:
            pool = np.arange(len(drone_windows))
        i0, i1 = int(s * SR), int(e * SR)
        need = i1 - i0
        dfade = int(0.05 * SR)
        clips = []
        while sum(len(c) for c in clips) - dfade * max(len(clips) - 1, 0) < need + dfade:
            w = drone_windows[int(rng.choice(pool))]
            clips.append(w / (np.sqrt(power(w)) + EPS))
        track = _crossfade_concat(clips, dfade)[:need]
        snr_db = snr_profile(t[i0:i1], s, e, peak)
        gain = np.sqrt(bg_pow[i0:i1] * 10 ** (snr_db / 10))
        drone[i0:i1] = track * gain
        snr_track[i0:i1] = snr_db
        passes.append(dict(start=s, end=e, peak_snr_db=peak, drone_type=dtype))

    audio = bg + drone
    audio = audio / (np.abs(audio).max() + EPS) * 0.7
    meta = dict(key=key, title=cfg["title"], sensor=cfg["sensor"], duration=cfg["duration"],
                passes=passes, snr_track=snr_track, background=timeline)
    return audio.astype(np.float32), meta
