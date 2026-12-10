"""Detector, drone-type classifier and unsupervised anomaly scorer."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED


def make_lgbm(n_estimators: int = 500) -> LGBMClassifier:
    return LGBMClassifier(n_estimators=n_estimators, learning_rate=0.04, num_leaves=31,
                          min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, reg_lambda=1.0, class_weight="balanced",
                          random_state=SEED, verbose=-1, n_jobs=-1)


def make_logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000,
                                                              class_weight="balanced"))


@dataclass
class CalibratedDetector:
    """Binary drone detector with Platt (logistic) calibration fitted on a held-out split.

    Platt scaling on the logit of the raw score is strictly monotone, so it keeps the
    ranking (AUC) intact and yields smooth, tie-free probabilities for thresholding."""
    model: object
    name: str = "detector"
    calibrator: LogisticRegression | None = None

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def raw_score(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    @staticmethod
    def _logit(s):
        s = np.clip(s, 1e-6, 1 - 1e-6)
        return np.log(s / (1 - s))[:, None]

    def calibrate(self, X, y):
        self.calibrator = LogisticRegression(max_iter=1000).fit(self._logit(self.raw_score(X)), y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        s = self.raw_score(X)
        return self.calibrator.predict_proba(self._logit(s))[:, 1] if self.calibrator is not None else s


@dataclass
class SiteBaseline:
    """Site-adaptive anomaly score.

    A global novelty detector trained on generic clutter cannot flag drones (they are not
    unusual relative to 50 kinds of sound). What *is* unusual is a change against the
    sensor's own recent background. Each sensor keeps a rolling baseline of its last
    `window` drone-free feature vectors and scores each new window by its robust distance
    (median / MAD, mean of the `top_k` largest per-feature z-scores) to that baseline.
    Windows the detector already flags are not absorbed into the baseline (gated update).
    Restricted to harmonic / modulation features (rotor tonality is what changes when a
    drone appears) and smoothed causally over 4 s. Output is squashed to 0..1 (0.5 at a
    distance of `ref`). This is a weak, label-free fallback for unknown platforms, not a
    replacement for the supervised detector."""
    scaler: object
    cols: np.ndarray | None = None   # feature subset (harmonic + modulation features)
    window: int = 240                # 2 min of history at 0.5 s hop
    min_windows: int = 30
    top_k: int = 4
    smooth: int = 8                  # causal moving average over 4 s
    ref: float = 3.0

    def run(self, F: np.ndarray, gate: np.ndarray) -> np.ndarray:
        Z = self.scaler.transform(F)
        if self.cols is not None:
            Z = Z[:, self.cols]
        k = min(self.top_k, Z.shape[1])
        raw = np.zeros(len(Z))
        buf = deque()
        for i in range(len(Z)):
            if len(buf) >= self.min_windows:
                B = Z[list(buf)]
                med = np.median(B, axis=0)
                mad = 1.4826 * np.median(np.abs(B - med), axis=0) + 0.25
                d = np.abs(Z[i] - med) / mad
                raw[i] = np.partition(d, -k)[-k:].mean()
            if not gate[i]:
                buf.append(i)
                if len(buf) > self.window:
                    buf.popleft()
        c = np.concatenate([[0.0], np.cumsum(raw)])
        idx = np.arange(len(raw))
        lo = np.maximum(idx + 1 - self.smooth, 0)
        sm = (c[idx + 1] - c[lo]) / (idx + 1 - lo)
        return sm / (sm + self.ref)


@dataclass
class ModelBundle:
    detector: CalibratedDetector
    type_clf: object                 # LGBM: P(mambo) ; classes bebop=0, mambo=1
    baseline: SiteBaseline
    feature_names: list
    threshold: float = 0.5
    n_of_m: tuple = (3, 5)
    meta: dict = field(default_factory=dict)

    TYPES = ("bebop", "mambo")

    def infer(self, F: np.ndarray) -> dict:
        t0 = time.perf_counter()
        p = self.detector.predict_proba(F)
        pt = self.type_clf.predict_proba(F)[:, 1]
        dt = (time.perf_counter() - t0) / max(len(F), 1)
        return dict(p_drone=p, p_mambo=pt, infer_s=dt)

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> "ModelBundle":
        return joblib.load(path)
