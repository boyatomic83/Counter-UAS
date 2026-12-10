"""Static report figures (matplotlib) for the README / Kaggle notebook."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# validated categorical order (light surface) + chrome tokens
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODEL_COLOR = {"lgbm_multi": C[0], "lgbm_clean": C[1], "logreg_multi": C[2]}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "semibold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "figure.dpi": 110,
    "savefig.bbox": "tight", "savefig.dpi": 160,
})


def _snr_x(sweep):
    labels = [d["label"] for d in sweep]
    return np.arange(len(labels)), labels


def fig_snr(metrics, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, title in ((axes[0], "auc", "ROC AUC by SNR"),
                           (axes[1], "tpr_at_1pct_fpr", "Detection rate at 1% false-positive rate")):
        for k, rows in metrics["snr_sweep"].items():
            x, labels = _snr_x(rows)
            y = [r[key] for r in rows]
            ax.plot(x, y, color=MODEL_COLOR[k], marker="o", ms=5, mec="white", mew=1.5,
                    label=metrics["models"][k])
        ax.set_xticks(x, labels)
        ax.set_xlabel("test SNR, dB (noise from unseen ESC-50 fold)")
        ax.set_title(title)
        ax.set_ylim(0.0 if key != "auc" else 0.45, 1.01)
    axes[0].legend(loc="lower left", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def fig_roc(metrics, path):
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    for i, (label, r) in enumerate(metrics["roc"].items()):
        col = C[1] if label.startswith("clean-trained") else C[[0, 2, 3, 6][min(i, 3)]]
        ax.plot(r["fpr"], r["tpr"], color=col, label=label,
                ls="--" if label.startswith("clean-trained") else "-")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_xlabel("false-positive rate (log)")
    ax.set_ylabel("true-positive rate")
    ax.set_title("ROC, noise-augmented LightGBM")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_tradeoff(metrics, path):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    rows = metrics["stream"]["tradeoff"]
    for i, (n, m) in enumerate(sorted({(r["n"], r["m"]) for r in rows})):
        rr = [r for r in rows if (r["n"], r["m"]) == (n, m)]
        ax.plot([max(r["false_alerts_per_hour"], 0.1) for r in rr], [r["detection_rate"] for r in rr],
                color=C[i], marker="o", ms=4, mec="white", mew=1, label=f"{n} of {m} windows")
    op = metrics["operating_point"]
    ax.plot(max(op["false_alerts_per_hour"], 0.1), op["detection_rate"], marker="D", ms=9,
            color=INK, mec="white", mew=2, ls="none", label="chosen operating point")
    ax.set_xscale("log")
    ax.set_xlabel("false alerts per hour (drone-free time, log; 0 shown at 0.1)")
    ax.set_ylabel("drone passes detected")
    ax.set_title("Alert trade-off on simulated perimeter streams")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_reliability(metrics, path):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
    for key, col, lab in (("raw", C[1], "raw score"), ("calibrated", C[0], "Platt-calibrated")):
        b = metrics["calibration"][key]
        ax.plot([r["confidence"] for r in b["bins"]], [r["observed"] for r in b["bins"]], color=col,
                marker="o", ms=5, mec="white", mew=1.5, label=f"{lab} (ECE {b['ece']:.3f})")
    ax.set_xlabel("predicted P(drone)")
    ax.set_ylabel("observed drone fraction")
    ax.set_title("Confidence calibration (test)")
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def fig_hard_negatives(metrics, path, k=14):
    rows = metrics["hard_negatives"][:k][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    y = np.arange(len(rows))
    h = 0.36
    ax.barh(y + h / 2, [r["fp_rate_clean"] for r in rows], height=h, color=C[1], label="clean training")
    ax.barh(y - h / 2, [r["fp_rate_multi"] for r in rows], height=h, color=C[0], label="noise-augmented")
    ax.set_yticks(y, [r["category"].replace("_", " ") for r in rows])
    ax.set_xlabel("false-positive rate on clean test clips")
    ax.set_title("Top confusers (non-drone sounds flagged as drone)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def fig_bands(metrics, path):
    b = metrics["importance"]["bands"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    centers = [np.sqrt(r["lo_hz"] * r["hi_hz"]) for r in b]
    widths = [r["hi_hz"] - r["lo_hz"] for r in b]
    ax.bar(centers, [r["importance"] for r in b], width=np.array(widths) * 0.85, color=C[0])
    ax.set_xscale("log")
    ax.set_xlabel("frequency band (Hz, log)")
    ax.set_ylabel("share of model gain")
    ax.set_title("Which frequency bands the detector relies on")
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def fig_scenario(stream, thr, path):
    res, meta = stream["res"], stream["meta"]
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
    spec = res["spec_db"]                              # (N, sub, mels)
    img = spec.reshape(-1, spec.shape[-1]).T
    t = res["times"]
    ax[0].imshow(img, aspect="auto", origin="lower", cmap="Blues",
                 extent=[t[0], t[-1], 0, img.shape[0]], vmin=np.percentile(img, 5), vmax=np.percentile(img, 99.5))
    ax[0].set_yticks([])
    ax[0].set_ylabel("mel bands")
    ax[0].set_title(f"{meta['title']}: spectrogram and detector confidence")
    ax[0].grid(False)
    for p in meta["passes"]:
        ax[1].axvspan(p["start"], p["end"], color=C[2], alpha=0.12, lw=0)
    ax[1].plot(t, res["p_drone"], color=C[0], lw=1.5, label="P(drone)")
    ax[1].axhline(thr, color=C[7], lw=1, label=f"threshold {thr:.2f}")
    for a in run_alerts_cached(t, res["p_drone"], thr):
        ax[1].axvspan(a[0], a[1], ymin=0.92, ymax=1.0, color=INK, lw=0)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_xlabel("time (s)   shaded: true drone pass   black bar: raised alert")
    ax[1].legend(fontsize=8, loc="upper right", ncol=2)
    fig.savefig(path)
    plt.close(fig)


def run_alerts_cached(t, p, thr):
    from .alerts import run_alerts
    return run_alerts(t, p, thr, 3, 5)


def make_figures(metrics, streams, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_snr(metrics, out / "snr_robustness.png")
    fig_roc(metrics, out / "roc.png")
    fig_tradeoff(metrics, out / "alert_tradeoff.png")
    fig_reliability(metrics, out / "calibration.png")
    fig_hard_negatives(metrics, out / "hard_negatives.png")
    fig_bands(metrics, out / "band_importance.png")
    for s in streams:
        fig_scenario(s, metrics["operating_point"]["threshold"], out / f"scenario_{s['key']}.png")
