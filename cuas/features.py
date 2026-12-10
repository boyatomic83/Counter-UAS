"""Hand-crafted acoustic features built on scipy (STFT / FFT / DCT).

Every feature is computed on a fixed 1 s window at 16 kHz, after a 100 Hz high-pass
front end, and is invariant to
overall gain (nothing depends on absolute level), so the model cannot learn a
"drone recordings happen to be louder" shortcut.

Feature groups
--------------
* band_*      relative log energy in 24 log-spaced bands (mean + std over time)
* spec_*      centroid, bandwidth, roll-off, flatness, flux, entropy (mean + std)
* wave_*      zero-crossing rate, kurtosis, skew, crest factor
* dyn_*       frame-energy dynamics (std, range in dB)
* mod_*       envelope modulation energy (2-20 / 20-80 / 80-250 Hz)
* harm_*      harmonic comb strength + f0, spectral peak count / energy share,
              frame-to-frame stationarity, peak-frequency stability
* cep_*       cepstral coefficients 1..13 of the log-mel spectrum (mean + std)
"""
from __future__ import annotations

import numpy as np
import scipy.fft
import scipy.signal
import scipy.stats
from numpy.lib.stride_tricks import sliding_window_view

from .config import (BAND_FMAX, BAND_FMIN, DISPLAY_SUBFRAMES, HPF_HZ, N_BANDS, N_FFT,
                     N_MELS_DISPLAY, SR, STFT_HOP, WIN)

EPS = 1e-10
_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR).astype(np.float32)
_HPF = scipy.signal.butter(4, HPF_HZ, "highpass", fs=SR, output="sos")


def highpass(X: np.ndarray) -> np.ndarray:
    """Zero-phase 4th-order Butterworth high-pass at HPF_HZ (the sensor front end)."""
    return scipy.signal.sosfiltfilt(_HPF, X, axis=-1).astype(np.float32)
N_CEP_MELS = 40
N_CEPS = 13


# --------------------------------------------------------------------------- #
# Filterbanks
# --------------------------------------------------------------------------- #
def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(n_mels: int, fmin: float = HPF_HZ, fmax: float = SR / 2) -> np.ndarray:
    """Triangular mel filterbank, shape (n_mels, n_bins)."""
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(mels)
    fb = np.zeros((n_mels, _FREQS.size), dtype=np.float32)
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (_FREQS - lo) / max(c - lo, 1e-6)
        down = (hi - _FREQS) / max(hi - c, 1e-6)
        fb[i] = np.clip(np.minimum(up, down), 0, None)
        if fb[i].sum() == 0:  # very narrow low bands: snap to nearest bin
            fb[i, np.argmin(np.abs(_FREQS - c))] = 1.0
    return fb


def band_matrix() -> tuple[np.ndarray, np.ndarray]:
    """Rectangular log-spaced band matrix (N_BANDS, n_bins) and band edges."""
    edges = np.geomspace(BAND_FMIN, BAND_FMAX, N_BANDS + 1)
    m = np.zeros((N_BANDS, _FREQS.size), dtype=np.float32)
    for b in range(N_BANDS):
        sel = (_FREQS >= edges[b]) & (_FREQS < edges[b + 1])
        if not sel.any():
            sel = np.zeros_like(sel)
            sel[np.argmin(np.abs(_FREQS - np.sqrt(edges[b] * edges[b + 1])))] = True
        m[b, sel] = 1.0 / sel.sum()
    return m, edges


_BANDS, BAND_EDGES = band_matrix()
_CEP_FB = mel_filterbank(N_CEP_MELS)
_DISPLAY_FB = mel_filterbank(N_MELS_DISPLAY)
_BIN_LO = int(np.searchsorted(_FREQS, HPF_HZ))
_HARM_LO = int(np.searchsorted(_FREQS, HPF_HZ))
_HARM_HI = int(np.searchsorted(_FREQS, 3000.0))
_PEAK_LO = int(np.searchsorted(_FREQS, 100.0))
_PEAK_HI = int(np.searchsorted(_FREQS, 4000.0))
_DF = SR / N_FFT


# --------------------------------------------------------------------------- #
# Names
# --------------------------------------------------------------------------- #
def _band_label(b: int) -> str:
    lo, hi = BAND_EDGES[b], BAND_EDGES[b + 1]
    return f"{int(round(lo))}-{int(round(hi))}Hz"


def feature_names() -> list[str]:
    names = []
    names += [f"band_mean_{_band_label(b)}" for b in range(N_BANDS)]
    names += [f"band_std_{_band_label(b)}" for b in range(N_BANDS)]
    for s in ("centroid", "bandwidth", "rolloff", "flatness", "flux", "entropy"):
        names += [f"spec_{s}_mean", f"spec_{s}_std"]
    names += ["wave_zcr_mean", "wave_zcr_std", "wave_kurtosis", "wave_skew", "wave_crest_db"]
    names += ["dyn_energy_std_db", "dyn_energy_range_db"]
    names += ["mod_2_20Hz", "mod_20_80Hz", "mod_80_250Hz"]
    names += ["harm_comb_strength", "harm_f0_hz", "harm_peak_count", "harm_peak_energy",
              "harm_stationarity", "harm_peakfreq_std_hz"]
    names += [f"cep_{i}_mean" for i in range(1, N_CEPS + 1)]
    names += [f"cep_{i}_std" for i in range(1, N_CEPS + 1)]
    return names


FEATURE_NAMES = feature_names()


def feature_band_index() -> np.ndarray:
    """For each feature, the analysis band it belongs to (-1 if not band-specific)."""
    idx = np.full(len(FEATURE_NAMES), -1)
    idx[:N_BANDS] = np.arange(N_BANDS)
    idx[N_BANDS:2 * N_BANDS] = np.arange(N_BANDS)
    return idx


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #
def stft_power(X: np.ndarray) -> np.ndarray:
    """Power spectrogram for a batch of windows. X (N, WIN) -> (N, F, T)."""
    _, _, Z = scipy.signal.stft(X, fs=SR, window="hann", nperseg=N_FFT,
                                noverlap=N_FFT - STFT_HOP, boundary=None,
                                padded=False, axis=-1)
    return (Z.real ** 2 + Z.imag ** 2).astype(np.float32)


def _mean_std(a: np.ndarray, axis: int = -1):
    return a.mean(axis=axis), a.std(axis=axis)


def _harmonic_features(P: np.ndarray):
    """Harmonic comb strength via autocorrelation of the whitened log spectrum."""
    N = P.shape[0]
    S = np.log10(P.mean(axis=2) + EPS)                     # (N, F) mean log spectrum
    # whiten: remove smooth spectral envelope (moving average over ~150 Hz)
    k = 11
    smooth = _moving_avg(S, k)
    W = np.clip(S - smooth, 0, None)                       # keep peaks only
    seg = W[:, _HARM_LO:_HARM_HI]
    seg = seg - seg.mean(axis=1, keepdims=True)
    n = seg.shape[1]
    # autocorrelation via FFT (scipy.fft)
    F = scipy.fft.rfft(seg, n=2 * n, axis=1)
    ac = scipy.fft.irfft(F * np.conj(F), axis=1)[:, :n]
    ac = ac / (ac[:, :1] + EPS)
    lag_lo = max(int(80 / _DF), 2)
    lag_hi = int(600 / _DF)
    win = ac[:, lag_lo:lag_hi + 1]
    comb = win.max(axis=1)
    f0 = (win.argmax(axis=1) + lag_lo) * _DF

    pk_count = np.zeros(N, dtype=np.float32)
    pk_energy = np.zeros(N, dtype=np.float32)
    lin = P.mean(axis=2)[:, _PEAK_LO:_PEAK_HI]
    wseg = W[:, _PEAK_LO:_PEAK_HI]
    for i in range(N):
        peaks, _ = scipy.signal.find_peaks(wseg[i], prominence=0.6)  # ~6 dB
        pk_count[i] = len(peaks)
        if len(peaks):
            pk_energy[i] = lin[i, peaks].sum() / (lin[i].sum() + EPS)

    # stationarity: cosine similarity of consecutive frame spectra
    L = np.log10(P[:, _PEAK_LO:_PEAK_HI, :] + EPS)
    L = L - L.mean(axis=1, keepdims=True)
    a, b = L[:, :, :-1], L[:, :, 1:]
    cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + EPS)
    stationarity = cos.mean(axis=1)
    peak_f = (P[:, _PEAK_LO:_PEAK_HI, :].argmax(axis=1) + _PEAK_LO) * _DF
    peak_std = peak_f.std(axis=1)
    return np.stack([comb, f0, pk_count, pk_energy, stationarity, peak_std], axis=1)


def _moving_avg(S: np.ndarray, k: int) -> np.ndarray:
    kernel = np.ones(k, dtype=np.float32) / k
    return scipy.signal.fftconvolve(S, kernel[None, :], mode="same", axes=1)


def _modulation_features(X: np.ndarray) -> np.ndarray:
    """Energy of the amplitude envelope's modulation spectrum in three bands."""
    hop = 32                                               # 2 ms -> 500 Hz envelope
    frames = sliding_window_view(X, 64, axis=1)[:, ::hop]
    env = np.sqrt((frames ** 2).mean(axis=2) + EPS)
    env = env / (env.mean(axis=1, keepdims=True) + EPS)
    env = env - env.mean(axis=1, keepdims=True)
    spec = np.abs(scipy.fft.rfft(env * np.hanning(env.shape[1]), axis=1)) ** 2
    fr = scipy.fft.rfftfreq(env.shape[1], hop / SR)
    tot = spec[:, fr >= 1].sum(axis=1) + EPS
    out = []
    for lo, hi in ((2, 20), (20, 80), (80, 250)):
        sel = (fr >= lo) & (fr < hi)
        out.append(spec[:, sel].sum(axis=1) / tot)
    return np.stack(out, axis=1)


def _extract_batch(X: np.ndarray) -> np.ndarray:
    X = highpass(X.astype(np.float32))
    # unit-RMS normalisation: features become exactly gain-invariant (EPS no longer matters)
    X = X / (np.sqrt((X.astype(np.float64) ** 2).mean(axis=1, keepdims=True)) + 1e-8).astype(np.float32)
    N = X.shape[0]
    P = stft_power(X)                                      # (N, F, T)
    frame_e = P.sum(axis=1) + EPS                          # (N, T)

    # ---- relative band energies ----------------------------------------
    B = np.einsum("bf,nft->nbt", _BANDS, P) + EPS
    Brel = 10 * np.log10(B / B.sum(axis=1, keepdims=True))
    band_m, band_s = _mean_std(Brel, axis=2)

    # ---- spectral shape -------------------------------------------------
    Pa = P[:, _BIN_LO:, :] + EPS
    f = _FREQS[_BIN_LO:][None, :, None]
    tot = Pa.sum(axis=1)
    cen = (f * Pa).sum(axis=1) / tot
    bw = np.sqrt((((f - cen[:, None, :]) ** 2) * Pa).sum(axis=1) / tot)
    cum = np.cumsum(Pa, axis=1) / tot[:, None, :]
    roll = _FREQS[_BIN_LO:][np.argmax(cum >= 0.85, axis=1)]
    flat = np.exp(np.log(Pa).mean(axis=1)) / Pa.mean(axis=1)
    pn = Pa / tot[:, None, :]
    flux = np.concatenate([np.zeros((N, 1), np.float32),
                           np.sqrt((np.clip(np.diff(pn, axis=2), 0, None) ** 2).sum(axis=1))], axis=1)
    ent = -(pn * np.log(pn)).sum(axis=1) / np.log(pn.shape[1])
    spec = []
    for a in (cen, bw, roll, flat, flux, ent):
        m, s = _mean_std(a, axis=1)
        spec += [m, s]
    spec = np.stack(spec, axis=1)

    # ---- waveform -------------------------------------------------------
    fr = sliding_window_view(X, N_FFT, axis=1)[:, ::STFT_HOP]
    sgn = np.signbit(fr)
    zcr = (sgn[:, :, 1:] != sgn[:, :, :-1]).mean(axis=2)
    rms = np.sqrt((X ** 2).mean(axis=1) + EPS)
    crest = 20 * np.log10(np.abs(X).max(axis=1) / rms + EPS)
    wave = np.stack([zcr.mean(1), zcr.std(1),
                     np.nan_to_num(scipy.stats.kurtosis(X, axis=1)),
                     np.nan_to_num(scipy.stats.skew(X, axis=1)), crest], axis=1)

    # ---- dynamics -------------------------------------------------------
    edb = 10 * np.log10(frame_e)
    dyn = np.stack([edb.std(axis=1),
                    np.percentile(edb, 95, axis=1) - np.percentile(edb, 5, axis=1)], axis=1)

    mod = _modulation_features(X)
    harm = _harmonic_features(P)

    # ---- cepstrum (DCT of log-mel, drop c0 = level) ---------------------
    M = np.log(np.einsum("mf,nft->nmt", _CEP_FB, P) + EPS)
    C = scipy.fft.dct(M, type=2, norm="ortho", axis=1)[:, 1:N_CEPS + 1, :]
    cep_m, cep_s = _mean_std(C, axis=2)

    out = np.concatenate([band_m, band_s, spec, wave, dyn, mod, harm, cep_m, cep_s], axis=1)
    return np.nan_to_num(out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(X: np.ndarray, batch: int = 256) -> np.ndarray:
    """Feature matrix for windows X (N, WIN) -> (N, n_features)."""
    X = np.atleast_2d(X)
    assert X.shape[1] == WIN, f"expected {WIN}-sample windows, got {X.shape[1]}"
    parts = [_extract_batch(X[i:i + batch]) for i in range(0, len(X), batch)]
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, len(FEATURE_NAMES)), np.float32)


def display_melspec(X: np.ndarray) -> np.ndarray:
    """Log-mel (dB) per window, pooled to DISPLAY_SUBFRAMES columns: (N, sub, mels)."""
    P = stft_power(highpass(np.atleast_2d(X)))
    M = np.einsum("mf,nft->nmt", _DISPLAY_FB, P)
    T = M.shape[2]
    edges = np.linspace(0, T, DISPLAY_SUBFRAMES + 1).astype(int)
    cols = [M[:, :, edges[i]:edges[i + 1]].mean(axis=2) for i in range(DISPLAY_SUBFRAMES)]
    return 10 * np.log10(np.stack(cols, axis=1) + EPS)
