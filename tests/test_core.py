import numpy as np
import pytest

from cuas.alerts import AlertEngine, run_alerts
from cuas.augment import mix_at_snr, pink_noise, power, snr_profile
from cuas.config import SR, WIN
from cuas.data import NoiseBank, fit_window
from cuas.evaluate import reliability, stream_metrics
from cuas.features import FEATURE_NAMES, extract_features


def tone(f, n=WIN, harmonics=6):
    t = np.arange(n) / SR
    return sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, harmonics + 1)).astype(np.float32)


def test_feature_shape_and_finite():
    rng = np.random.default_rng(0)
    X = np.stack([tone(180), rng.standard_normal(WIN).astype(np.float32), np.zeros(WIN, np.float32)])
    F = extract_features(X)
    assert F.shape == (3, len(FEATURE_NAMES))
    assert np.isfinite(F).all()


def test_features_gain_invariant():
    x = tone(200) + 0.05 * np.random.default_rng(1).standard_normal(WIN).astype(np.float32)
    F1, F2 = extract_features(np.stack([x, 0.01 * x]))
    np.testing.assert_allclose(F1, F2, rtol=1e-3, atol=1e-3)


def test_harmonic_feature_separates_tone_from_noise():
    i = FEATURE_NAMES.index("harm_comb_strength")
    F = extract_features(np.stack([tone(220), np.random.default_rng(2).standard_normal(WIN).astype(np.float32)]))
    assert F[0, i] > F[1, i]


def test_mix_at_snr_hits_target():
    rng = np.random.default_rng(3)
    bank = NoiseBank(clips={"test": [pink_noise(5 * SR, rng)]}, cats={"test": ["pink"]})
    clean = tone(150)[None, :]
    for snr in (-10, 0, 10):
        r = np.random.default_rng(4)
        y = mix_at_snr(clean, snr, bank, "test", r, floor_db=200)[0]
        # recover the noise by subtracting the scaled clean signal
        scale = np.dot(y, clean[0]) / np.dot(clean[0], clean[0])
        noise = y - scale * clean[0]
        est = 10 * np.log10(power(scale * clean[0]) / power(noise))
        assert abs(est - snr) < 0.5


def test_fit_window_wraps_short_clips():
    x = np.arange(10, dtype=np.float32)
    y = fit_window(x, 25)
    assert len(y) == 25 and y[10] == 0 and y[24] == 4


def test_alert_engine_n_of_m_and_hysteresis():
    eng = AlertEngine(threshold=0.5, n=3, m=5)
    seq = [0.9, 0.1, 0.9, 0.9, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1]
    events = [eng.update(i, p)["event"] for i, p in enumerate(seq)]
    assert events[3] == "alert_start"          # third hit within 5 windows
    assert "alert_end" in events and events.index("alert_end") == 8   # cleared once 5 misses in a row


def test_run_alerts_and_stream_metrics():
    t = np.arange(0, 200, 0.5)
    p = np.where((t > 50) & (t < 80), 0.95, 0.05)
    p[300] = 0.99                              # isolated spike: should be debounced away
    alerts = run_alerts(t, p, 0.5, 3, 5)
    assert len(alerts) == 1
    m = stream_metrics(t, p, [dict(start=48, end=82)], 200, 0.5, 3, 5)
    assert m["detected"] == 1 and m["false_alerts"] == 0


def test_snr_profile_peaks_mid_pass():
    t = np.linspace(0, 60, 61)
    s = snr_profile(t, 0, 60, 10)
    assert s.argmax() == 30 and s[0] == pytest.approx(-25)


def test_reliability_perfect():
    p = np.linspace(0, 1, 1001)
    y = (np.random.default_rng(5).random(1001) < p).astype(int)
    assert reliability(y, p)["ece"] < 0.06
