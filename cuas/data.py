"""Dataset discovery, manifests, leakage-safe splits and audio loading.

Sources (Kaggle)
----------------
* amineipad/drone-sound-audio-detection  -> Binary_Drone_Audio/{yes_drone,unknown}
  - yes_drone: 1 s clips of Parrot Bebop / Mambo drones (16 kHz)
  - unknown:   ESC-50 clips sliced into 1 s pieces + a few noise recordings
* mmoreaux/environmental-sound-classification-50  -> esc50.csv + 5 s clips

Split policy
------------
* Drone clips are split by *source recording* (filename prefix), so slices of
  the same recording never straddle train and test.
* Everything derived from ESC-50 follows ESC-50's own folds:
  folds 1-3 train, 4 validation (calibration / threshold), 5 test.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
import soundfile as sf

from .config import ESC_FOLDS, NOISE_CATEGORIES, SEED, SR, WIN

SEARCH_ROOTS = [os.environ.get("CUAS_DATA", ""), "/kaggle/input", "./data", "../data",
                str(Path.home() / "data")]

_ESC_SLICE = re.compile(r"^(\d)-(\d+)-([A-Z])-(\d+)(\d)\.wav$")


@dataclass
class DataPaths:
    drone_dir: Path        # .../yes_drone
    unknown_dir: Path      # .../unknown
    esc_csv: Path          # .../esc50.csv
    esc_audio: Path        # directory holding ESC-50 wavs


def _walk_find(root: Path, predicate, max_depth: int = 7):
    root = Path(root)
    if not root.exists():
        return None
    base = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        p = Path(dirpath)
        if len(p.parts) - base > max_depth:
            dirnames[:] = []
            continue
        hit = predicate(p, dirnames, filenames)
        if hit is not None:
            return hit
    return None


def find_data(roots=None) -> DataPaths:
    roots = [r for r in (roots or SEARCH_ROOTS) if r]
    drone = unknown = csv = None
    for r in roots:
        drone = drone or _walk_find(r, lambda p, d, f: p if p.name == "yes_drone" else None)
        unknown = unknown or _walk_find(r, lambda p, d, f: p if p.name == "unknown" and any(x.endswith(".wav") for x in f[:5]) else None)
        csv = csv or _walk_find(r, lambda p, d, f: p / "esc50.csv" if "esc50.csv" in f else None)
    if not (drone and unknown and csv):
        raise FileNotFoundError(
            "Could not locate datasets. Attach Kaggle datasets "
            "'amineipad/drone-sound-audio-detection' and "
            "'mmoreaux/environmental-sound-classification-50', or set CUAS_DATA. "
            f"found drone={drone} unknown={unknown} esc50.csv={csv}")
    first = pd.read_csv(csv).filename.iloc[0]
    audio = _walk_find(csv.parent, lambda p, d, f: p if first in f else None)
    if audio is None:
        raise FileNotFoundError(f"ESC-50 audio not found under {csv.parent}")
    return DataPaths(Path(drone), Path(unknown), Path(csv), Path(audio))


# --------------------------------------------------------------------------- #
# Manifests
# --------------------------------------------------------------------------- #
def _drone_group(name: str) -> str:
    return re.sub(r"_\d+_?\.wav$", "", name)


def _drone_type(name: str) -> str:
    n = name.lower()
    return "bebop" if "bebop" in n else "mambo"


def _hash_split(key: str, fracs=(0.7, 0.15, 0.15)) -> str:
    h = int(hashlib.md5(f"{SEED}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if h < fracs[0] else ("val" if h < fracs[0] + fracs[1] else "test")


def drone_manifest(paths: DataPaths) -> pd.DataFrame:
    rows = []
    for f in sorted(paths.drone_dir.glob("*.wav")):
        g = _drone_group(f.name)
        rows.append(dict(path=str(f), label=1, category="drone", drone_type=_drone_type(f.name),
                         group=g, split=_hash_split(g), source="drone"))
    return pd.DataFrame(rows)


def background_manifest(paths: DataPaths) -> pd.DataFrame:
    esc = pd.read_csv(paths.esc_csv)
    target_to_cat = dict(zip(esc.target, esc.category))
    fold_of = {v: k for k, vs in ESC_FOLDS.items() for v in vs}
    rows = []
    for f in sorted(paths.unknown_dir.glob("*.wav")):
        m = _ESC_SLICE.match(f.name)
        if m:
            fold, src, take, target, _slice = m.groups()
            cat = target_to_cat.get(int(target), f"esc_{target}")
            rows.append(dict(path=str(f), label=0, category=cat, drone_type="none",
                             group=f"esc-{fold}-{src}-{take}", split=fold_of[int(fold)],
                             source="esc50"))
        else:
            cat = re.sub(r"\d+$", "", f.stem).strip("_") or "noise"
            rows.append(dict(path=str(f), label=0, category=cat, drone_type="none",
                             group=f.stem, split=_hash_split(f.stem), source="noise"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Audio IO
# --------------------------------------------------------------------------- #
def load_audio(path: str, sr: int = SR) -> np.ndarray:
    x, fs = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if fs != sr:
        g = np.gcd(int(fs), int(sr))
        x = scipy.signal.resample_poly(x, sr // g, int(fs) // g).astype(np.float32)
    return x


def fit_window(x: np.ndarray, n: int = WIN) -> np.ndarray:
    """Centre-crop or wrap-pad (tile, not zero-pad) to exactly n samples."""
    if len(x) == 0:
        return np.zeros(n, np.float32)
    if len(x) >= n:
        s = (len(x) - n) // 2
        return x[s:s + n]
    reps = int(np.ceil(n / len(x)))
    return np.tile(x, reps)[:n]


def load_windows(paths, n_jobs: int = -1) -> np.ndarray:
    from joblib import Parallel, delayed
    arrs = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(lambda p: fit_window(load_audio(p)))(p) for p in paths)
    return np.stack(arrs).astype(np.float32) if arrs else np.zeros((0, WIN), np.float32)


@dataclass
class NoiseBank:
    """Full-length (5 s) ESC-50 clips per split, used to corrupt clips at a given SNR."""
    clips: dict      # split -> list[np.ndarray]
    cats: dict       # split -> list[str]

    def pick(self, split: str, rng: np.random.Generator, categories=None):
        idx = np.arange(len(self.clips[split]))
        if categories is not None:
            idx = np.array([i for i in idx if self.cats[split][i] in categories])
        i = int(rng.choice(idx))
        return self.clips[split][i], self.cats[split][i]


def load_noise_bank(paths: DataPaths, categories=NOISE_CATEGORIES, n_jobs: int = -1) -> NoiseBank:
    from joblib import Parallel, delayed
    esc = pd.read_csv(paths.esc_csv)
    esc = esc[esc.category.isin(categories)]
    clips, cats = {}, {}
    for split, folds in ESC_FOLDS.items():
        sub = esc[esc.fold.isin(folds)]
        arrs = Parallel(n_jobs=n_jobs, batch_size=16)(
            delayed(load_audio)(str(paths.esc_audio / fn)) for fn in sub.filename)
        keep = [i for i, a in enumerate(arrs) if np.sqrt(np.mean(a ** 2)) > 1e-4]
        clips[split] = [arrs[i] for i in keep]
        cats[split] = [sub.category.iloc[i] for i in keep]
    return NoiseBank(clips, cats)


def build_manifest(paths: DataPaths, max_neg_train: int = 3500, max_neg_val: int = 1200,
                   seed: int = SEED) -> pd.DataFrame:
    """Combined manifest. Negatives are subsampled for train/val; the test fold is kept whole
    so per-category false-positive rates are measured on every test clip."""
    d = drone_manifest(paths)
    b = background_manifest(paths)
    rng = np.random.default_rng(seed)
    parts = [d, b[b.split == "test"]]
    for split, cap in (("train", max_neg_train), ("val", max_neg_val)):
        s = b[b.split == split]
        if len(s) > cap:
            s = s.iloc[np.sort(rng.choice(len(s), cap, replace=False))]
        parts.append(s)
    return pd.concat(parts, ignore_index=True)
