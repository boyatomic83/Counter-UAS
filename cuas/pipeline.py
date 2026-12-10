"""End-to-end pipeline: data -> noisy training sets -> models -> robustness evaluation
-> scenario replays -> artifacts (models/, reports/metrics.json, reports/figures, reports/replays).

    python -m cuas.pipeline                 # full run
    python -m cuas.pipeline --quick         # small subsample, for smoke tests
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .augment import SCENARIOS, channel_augment, make_scenario, mix_at_snr, pink_noise, power
from .alerts import run_alerts
from .config import (HARD_NEGATIVE_CATEGORIES, HOP_S, SEED, SNR_GRID, SR, TRAIN_SNR_RANGE, WIN)
from .data import build_manifest, find_data, load_noise_bank, load_windows
from .evaluate import binary_metrics, reliability, roc_points, stream_metrics, window_truth
from .features import BAND_EDGES, FEATURE_NAMES, extract_features, feature_band_index
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .models import (CalibratedDetector, ModelBundle, SiteBaseline, make_lgbm, make_logreg)
from .stream import analyze_stream, export_replay

TARGET_VAL_FPR = 0.02          # window-level FPR used to set each model's clip-level threshold
FA_BUDGET_PER_HOUR = 2.0       # false-alert budget when choosing the stream operating point
DEFAULT_N_OF_M = (3, 5)
MODEL_LABELS = {
    "lgbm_multi": "LightGBM, noise-augmented training",
    "lgbm_clean": "LightGBM, clean training only",
    "logreg_multi": "Logistic regression, noise-augmented",
}


def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass
class Split:
    X: np.ndarray          # raw windows
    types: np.ndarray      # drone type per window ('none' for background)
    cats: np.ndarray       # category per window


def _noise_only(bank, split, n, rng) -> np.ndarray:
    out = np.empty((n, WIN), np.float32)
    for i in range(n):
        clip, _ = bank.pick(split, rng)
        s = int(rng.integers(0, max(len(clip) - WIN, 1)))
        seg = clip[s:s + WIN]
        if len(seg) < WIN:
            seg = np.pad(seg, (0, WIN - len(seg)), mode="wrap")
        seg = seg + pink_noise(WIN, rng) * np.sqrt(max(power(seg), 1e-10) / 10 ** 4.5)
        out[i] = seg / (np.abs(seg).max() + 1e-9) * 0.5
    return out


def _threshold_at_fpr(p_neg: np.ndarray, target: float) -> float:
    return float(np.clip(np.quantile(p_neg, 1 - target), 0.05, 0.99))


def run(out_dir="reports", model_dir="models", quick=False, data_roots=None):
    t_start = time.time()
    out, mdir = Path(out_dir), Path(model_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "replays").mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ------------------------------------------------------------------ data
    paths = find_data(data_roots)
    log(f"data: {paths}")
    man = build_manifest(paths, max_neg_train=800 if quick else 3500,
                         max_neg_val=300 if quick else 1200)
    if quick:
        man = pd.concat([man[man.label == 1].sample(frac=0.5, random_state=SEED),
                         man[(man.label == 0) & (man.split != "test")],
                         man[(man.label == 0) & (man.split == "test")].sample(600, random_state=SEED)])
    man = man.reset_index(drop=True)
    log(f"manifest: {len(man)} clips\n{man.groupby(['split', 'label']).size().unstack()}")
    W = load_windows(man.path.tolist())
    bank = load_noise_bank(paths)
    log(f"windows {W.shape}, noise bank " + ", ".join(f"{k}={len(v)}" for k, v in bank.clips.items()))

    def split(name, label):
        sel = ((man.split == name) & (man.label == label)).to_numpy()
        return Split(W[sel], man.drone_type.to_numpy()[sel], man.category.to_numpy()[sel])

    D = {s: split(s, 1) for s in ("train", "val", "test")}
    N = {s: split(s, 0) for s in ("train", "val", "test")}

    K_AUG = 2 if quick else 3
    lo, hi = TRAIN_SNR_RANGE

    def feats(X):
        return extract_features(X)

    # --------------------------------------------------------- training sets
    log("building training sets (clean + multi-condition)")
    Fd_clean = feats(mix_at_snr(D["train"].X, None, bank, "train", rng))
    Fn_clean = feats(mix_at_snr(N["train"].X, None, bank, "train", rng))
    # multi-condition = additive noise at random SNR + random channel colouring (both classes)
    Fd_noisy = feats(np.concatenate([channel_augment(mix_at_snr(D["train"].X, rng.uniform(lo, hi, len(D["train"].X)),
                                                                bank, "train", rng), rng) for _ in range(K_AUG)]))
    Fn_noisy = feats(channel_augment(mix_at_snr(N["train"].X, rng.uniform(lo, hi, len(N["train"].X)),
                                                bank, "train", rng), rng))
    Fn_only = feats(channel_augment(_noise_only(bank, "train", 400 if quick else 1500, rng), rng))

    Xc = np.vstack([Fd_clean, Fn_clean])
    yc = np.r_[np.ones(len(Fd_clean)), np.zeros(len(Fn_clean))]
    Xm = np.vstack([Fd_clean, Fd_noisy, Fn_clean, Fn_noisy, Fn_only])
    ym = np.r_[np.ones(len(Fd_clean) + len(Fd_noisy)), np.zeros(len(Fn_clean) + len(Fn_noisy) + len(Fn_only))]
    types_tr = np.tile(D["train"].types, 1 + K_AUG)

    log("building validation set")
    Fvd = feats(np.concatenate([mix_at_snr(D["val"].X, None, bank, "val", rng)] +
                               [mix_at_snr(D["val"].X, rng.uniform(lo, hi, len(D["val"].X)), bank, "val", rng)
                                for _ in range(K_AUG)]))
    Fvn = feats(np.concatenate([mix_at_snr(N["val"].X, None, bank, "val", rng),
                                mix_at_snr(N["val"].X, rng.uniform(lo, hi, len(N["val"].X)), bank, "val", rng),
                                _noise_only(bank, "val", 150 if quick else 400, rng)]))
    Xv = np.vstack([Fvd, Fvn])
    yv = np.r_[np.ones(len(Fvd)), np.zeros(len(Fvn))]

    # ---------------------------------------------------------------- models
    log(f"training: clean set {Xc.shape}, multi-condition set {Xm.shape}")
    n_est = 200 if quick else 500
    models = {
        "lgbm_multi": CalibratedDetector(make_lgbm(n_est), "lgbm_multi").fit(Xm, ym),
        "lgbm_clean": CalibratedDetector(make_lgbm(n_est), "lgbm_clean").fit(Xc, yc),
        "logreg_multi": CalibratedDetector(make_logreg(), "logreg_multi").fit(Xm, ym),
    }
    thresholds = {}
    for k, mdl in models.items():
        mdl.calibrate(Xv, yv)
        thresholds[k] = _threshold_at_fpr(mdl.predict_proba(Fvn), TARGET_VAL_FPR)
    log(f"thresholds @ {TARGET_VAL_FPR:.0%} val FPR: {thresholds}")

    type_clf = make_lgbm(300 if not quick else 150)
    type_clf.set_params(class_weight=None)
    Fd_all = np.vstack([Fd_clean, Fd_noisy])
    type_clf.fit(Fd_all, (types_tr == "mambo").astype(int))

    anom_cols = np.array([i for i, n in enumerate(FEATURE_NAMES) if n.startswith(("harm_", "mod_"))])
    baseline = SiteBaseline(scaler=StandardScaler().fit(np.vstack([Fn_clean, Fn_noisy, Fn_only])), cols=anom_cols)

    bundle = ModelBundle(detector=models["lgbm_multi"], type_clf=type_clf, baseline=baseline,
                         feature_names=FEATURE_NAMES, threshold=thresholds["lgbm_multi"],
                         n_of_m=DEFAULT_N_OF_M,
                         meta=dict(version=__version__, trained_at=datetime.now(timezone.utc).isoformat()))

    # ------------------------------------------------------- SNR robustness
    log("SNR sweep on held-out test split")
    sweep = {k: [] for k in models}
    type_sweep = []
    pooled = dict(y=[], raw=[], cal=[])
    rocs = {}
    test_neg_clean = None
    for i, snr in enumerate(SNR_GRID):
        r = np.random.default_rng(SEED + 100 + i)          # identical noise for every model
        Fd = feats(mix_at_snr(D["test"].X, snr, bank, "test", r))
        Fn = feats(mix_at_snr(N["test"].X, snr, bank, "test", r))
        F = np.vstack([Fd, Fn])
        y = np.r_[np.ones(len(Fd)), np.zeros(len(Fn))]
        label = "clean" if snr is None else f"{snr:+d}"
        for k, mdl in models.items():
            p = mdl.predict_proba(F)
            m = binary_metrics(y, p, thresholds[k])
            m.update(snr=snr, label=label)
            sweep[k].append(m)
            if k == "lgbm_multi":
                if snr is None or snr >= -10:
                    pooled["y"].append(y)
                    pooled["raw"].append(mdl.raw_score(F))
                    pooled["cal"].append(p)
                if snr is None:
                    test_neg_clean = dict(p_multi=p[len(Fd):])
                if snr in (None, 10, 0, -10):
                    rocs["clean" if snr is None else f"{snr:+d} dB"] = roc_points(y, p)
            if k == "lgbm_clean" and snr is None:
                test_neg_clean["p_clean"] = p[len(Fd):]
            if k == "lgbm_clean" and snr == 0:
                rocs["clean-trained @ 0 dB"] = roc_points(y, p)
        pt = type_clf.predict_proba(Fd)[:, 1]
        truth = (D["test"].types == "mambo")
        type_sweep.append(dict(snr=snr, label=label, accuracy=float(((pt >= 0.5) == truth).mean())))
        log(f"  {label:>7}: " + "  ".join(f"{k} AUC={sweep[k][-1]['auc']:.3f} TPR={sweep[k][-1]['tpr']:.2f} FPR={sweep[k][-1]['fpr']:.3f}" for k in models))

    # ------------------------------------------------------- channel shift
    import scipy.signal as ss
    log("channel-shift robustness (unseen microphone responses)")
    shifts = {"as recorded": None,
              "high-pass 200 Hz": ss.butter(4, 200, "highpass", fs=SR, output="sos"),
              "high-pass 400 Hz": ss.butter(4, 400, "highpass", fs=SR, output="sos"),
              "low-pass 4 kHz": ss.butter(4, 4000, "lowpass", fs=SR, output="sos"),
              "band-pass 300 Hz-3.4 kHz (radio/phone)": ss.butter(4, [300, 3400], "bandpass", fs=SR, output="sos")}
    channel = []
    for snr in (None, 0):
        r = np.random.default_rng(SEED + 300 + (0 if snr is None else 1))
        Xd0 = mix_at_snr(D["test"].X, snr, bank, "test", r)
        Xn0 = mix_at_snr(N["test"].X, snr, bank, "test", r)
        y = np.r_[np.ones(len(Xd0)), np.zeros(len(Xn0))]
        for name, sos in shifts.items():
            Z = np.vstack([Xd0, Xn0])
            if sos is not None:
                Z = ss.sosfiltfilt(sos, Z, axis=1).astype(np.float32)
            F = feats(Z)
            row = dict(condition=name, snr="clean" if snr is None else f"{snr:+d}")
            for k in ("lgbm_multi", "lgbm_clean"):
                row[f"auc_{k}"] = float(binary_metrics(y, models[k].predict_proba(F), thresholds[k])["auc"])
            channel.append(row)
            log(f"  {row['snr']:>5} {name:<38} augmented={row['auc_lgbm_multi']:.3f} clean-trained={row['auc_lgbm_clean']:.3f}")

    # ------------------------------------------------------------ calibration
    y_all = np.concatenate(pooled["y"])
    calib = dict(raw=reliability(y_all, np.concatenate(pooled["raw"])),
                 calibrated=reliability(y_all, np.concatenate(pooled["cal"])))

    # --------------------------------------------------------- hard negatives
    cats = N["test"].cats
    hn = []
    for c in sorted(set(cats)):
        sel = cats == c
        hn.append(dict(category=str(c), n=int(sel.sum()),
                       fp_rate_multi=float((test_neg_clean["p_multi"][sel] >= thresholds["lgbm_multi"]).mean()),
                       fp_rate_clean=float((test_neg_clean["p_clean"][sel] >= thresholds["lgbm_clean"]).mean()),
                       mean_p_multi=float(test_neg_clean["p_multi"][sel].mean()),
                       hard=c in HARD_NEGATIVE_CATEGORIES))
    hn.sort(key=lambda d: -d["fp_rate_multi"])

    # ------------------------------------------------------ feature importance
    booster = models["lgbm_multi"].model.booster_
    gain = booster.feature_importance("gain")
    gain = gain / gain.sum()
    order = np.argsort(-gain)
    top = [dict(feature=FEATURE_NAMES[j], importance=float(gain[j])) for j in order[:20]]
    bidx = feature_band_index()
    bands = []
    for b in range(len(BAND_EDGES) - 1):
        bands.append(dict(lo_hz=float(BAND_EDGES[b]), hi_hz=float(BAND_EDGES[b + 1]),
                          importance=float(gain[bidx == b].sum())))
    groups = {}
    for name, g in zip(FEATURE_NAMES, gain):
        groups[name.split("_")[0]] = groups.get(name.split("_")[0], 0.0) + float(g)

    # --------------------------------------------------- scenarios & alerting
    # Operating point (threshold, N-of-M) is chosen on *validation* streams built from
    # validation drones + validation clutter, then reported on unseen *test* streams.
    clutter_min = 8 if quick else 40

    def build_streams(split_name, seed):
        r = np.random.default_rng(seed)
        out_streams = []
        keys = list(SCENARIOS)
        SCENARIOS["_clutter"] = dict(title="Clutter only (no drone)", sensor="-", passes=[],
                                     duration=clutter_min * 60, categories=sorted(set(bank.cats[split_name])))
        try:
            for key in keys + ["_clutter"]:
                audio, meta = make_scenario(key, D[split_name].X, D[split_name].types, bank, r, split=split_name)
                res = analyze_stream(audio, bundle)
                out_streams.append(dict(key=key, times=res["times"], p=res["p_drone"], passes=meta["passes"],
                                        duration=meta["duration"], meta=meta, res=res))
        finally:
            SCENARIOS.pop("_clutter")
        return out_streams

    def aggregate(streams, thr, n, m):
        tot = dict(passes=0, detected=0, false_alerts=0, free_s=0.0, lat=[], raw_fp=0.0)
        for st in streams:
            r = stream_metrics(st["times"], st["p"], st["passes"], st["duration"], thr, n, m, HOP_S)
            free = st["duration"] - sum(p["end"] - p["start"] for p in st["passes"])
            tot["passes"] += r["passes"]
            tot["detected"] += r["detected"]
            tot["false_alerts"] += r["false_alerts"]
            tot["raw_fp"] += r["raw_window_fp_per_hour"] * free / 3600
            tot["free_s"] += free
            if r["mean_latency_s"] is not None:
                tot["lat"].append(r["mean_latency_s"])
        h = tot["free_s"] / 3600
        return dict(threshold=round(float(thr), 3), n=n, m=m,
                    detection_rate=tot["detected"] / max(tot["passes"], 1),
                    false_alerts_per_hour=tot["false_alerts"] / h,
                    raw_window_fp_per_hour=tot["raw_fp"] / h,
                    mean_latency_s=float(np.mean(tot["lat"])) if tot["lat"] else None)

    NM = [(1, 1), (2, 3), (3, 5), (4, 6)]
    THR = np.round(np.arange(0.05, 0.96, 0.05), 2)
    log("validation streams -> choose operating point")
    val_streams = build_streams("val", SEED + 5)
    val_grid = [aggregate(val_streams, t, n, m) for (n, m) in NM for t in THR]
    ok = [g for g in val_grid if g["false_alerts_per_hour"] <= FA_BUDGET_PER_HOUR]
    best = max(ok or val_grid, key=lambda g: (g["detection_rate"], -g["false_alerts_per_hour"],
                                              -(g["mean_latency_s"] or 1e9)))
    bundle.threshold, bundle.n_of_m = float(best["threshold"]), (best["n"], best["m"])
    log(f"  chosen: thr={bundle.threshold} {best['n']}-of-{best['m']} (val: det={best['detection_rate']:.2f}, "
        f"FA/h={best['false_alerts_per_hour']:.1f})")

    log("test streams")
    streams = build_streams("test", SEED + 7)
    for st in streams[:-1]:
        (out / "replays" / f"{st['key']}.json").write_text(json.dumps(export_replay(st["meta"], st["res"]),
                                                                      separators=(",", ":")))
        log(f"  {st['key']}: {len(st['times'])} windows")
    tradeoff = [aggregate(streams, t, n, m) for (n, m) in NM for t in THR]
    op = aggregate(streams, bundle.threshold, *bundle.n_of_m)
    op["selected_on"] = "validation streams"
    op["val"] = best
    per_scenario = []
    anomaly_eval = []
    for st in streams[:-1]:
        r = stream_metrics(st["times"], st["p"], st["passes"], st["duration"], bundle.threshold, *bundle.n_of_m)
        r.update(key=st["key"], title=st["meta"]["title"], sensor=st["meta"]["sensor"])
        per_scenario.append(r)
        truth = window_truth(st["times"], st["passes"])
        snr_w = st["meta"]["snr_track"][np.clip((st["times"] * SR).astype(int), 0, len(st["meta"]["snr_track"]) - 1)]
        audible = truth & (snr_w >= -10)
        sel = audible | ~truth
        anomaly_eval.append(dict(key=st["key"], title=st["meta"]["title"],
                                 auc_anomaly=float(roc_auc_score(audible[sel], st["res"]["anomaly"][sel])),
                                 auc_detector=float(roc_auc_score(audible[sel], st["p"][sel]))))
    free_h = sum(st["duration"] - sum(p["end"] - p["start"] for p in st["passes"]) for st in streams) / 3600

    # ------------------------------------------------------------------ timing
    probe = D["test"].X[:256]
    t0 = time.perf_counter(); Fp = extract_features(probe); t1 = time.perf_counter()
    inf = bundle.infer(Fp)
    timing = dict(feature_ms_per_window=(t1 - t0) / len(probe) * 1000,
                  inference_ms_per_window=inf["infer_s"] * 1000,
                  windows_per_second_realtime=1 / HOP_S)

    # ---------------------------------------------------------------- persist
    bundle.meta.update(threshold_source=f"validation streams, max detection with <= {FA_BUDGET_PER_HOUR} false alerts/h",
                       rule=f"{bundle.n_of_m[0]}-of-{bundle.n_of_m[1]} @ {bundle.threshold}")
    bundle.save(mdir / "cuas_bundle.joblib")

    metrics = dict(
        generated_at=datetime.now(timezone.utc).isoformat(),
        runtime=dict(host="kaggle" if Path("/kaggle").exists() else platform.node(),
                     python=platform.python_version(), quick=quick,
                     minutes=round((time.time() - t_start) / 60, 1)),
        version=__version__,
        dataset=dict(
            sources=["amineipad/drone-sound-audio-detection", "mmoreaux/environmental-sound-classification-50"],
            counts={f"{s}_{'drone' if l else 'background'}": int(((man.split == s) & (man.label == l)).sum())
                    for s in ("train", "val", "test") for l in (0, 1)},
            train_windows_clean=int(len(Xc)), train_windows_multi=int(len(Xm)),
            val_windows=int(len(Xv)), n_features=len(FEATURE_NAMES),
            noise_bank={k: len(v) for k, v in bank.clips.items()},
            split_policy="drones by source recording; ESC-50 by fold (1-3 train, 4 val, 5 test)"),
        models=MODEL_LABELS, primary_model="lgbm_multi",
        thresholds=thresholds, target_val_fpr=TARGET_VAL_FPR,
        operating_point=op,
        snr_sweep=sweep, type_sweep=type_sweep,
        roc=rocs, calibration=calib, hard_negatives=hn, channel_shift=channel,
        importance=dict(top=top, bands=bands, groups=groups),
        stream=dict(tradeoff=tradeoff, val_tradeoff=val_grid, per_scenario=per_scenario,
                    drone_free_hours=free_h, fa_budget_per_hour=FA_BUDGET_PER_HOUR,
                    scenarios={k: dict(title=v["title"], sensor=v["sensor"], passes=v["passes"],
                                       categories=v["categories"]) for k, v in SCENARIOS.items()}),
        anomaly=dict(method="site-adaptive robust baseline (rolling median/MAD, gated update)",
                     per_scenario=anomaly_eval),
        timing=timing,
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log(f"wrote {out / 'metrics.json'} and {mdir / 'cuas_bundle.joblib'}")

    try:
        from .plots import make_figures
        make_figures(metrics, streams[:-1], out / "figures")
        log(f"figures in {out / 'figures'}")
    except Exception as e:  # figures are optional
        log(f"figure generation failed: {e!r}")
    log(f"done in {(time.time() - t_start) / 60:.1f} min")
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--models", default="models")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data", nargs="*", default=None, help="dataset search roots")
    a = ap.parse_args()
    run(a.out, a.models, a.quick, a.data)


if __name__ == "__main__":
    main()
