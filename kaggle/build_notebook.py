"""Build the self-contained Kaggle notebook from the cuas package.

The notebook writes the package with %%writefile cells (no internet / pip needed on
Kaggle), runs the full pipeline on the attached datasets and renders the report.

    python kaggle/build_notebook.py        # -> kaggle/counter-uas-acoustic-pipeline.ipynb
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["__init__", "config", "data", "features", "augment", "models", "alerts", "evaluate",
           "stream", "plots", "pipeline"]


def md(src):
    return dict(cell_type="markdown", metadata={}, source=src.strip("\n").splitlines(True))


def code(src, hidden=False):
    meta = {"_kg_hide-input": True} if hidden else {}
    return dict(cell_type="code", metadata=meta, execution_count=None, outputs=[],
                source=src.strip("\n").splitlines(True))


cells = [md("""
# Counter-UAS acoustic detection: noise-robust drone detection pipeline

Detect small drones (Parrot Bebop / Mambo) from 1-second microphone windows against cluttered
perimeter background, and measure how detection holds up as noise increases.

* **Signal processing (scipy):** 100 Hz high-pass front end, STFT, 24 log-band energies,
  spectral shape, harmonic-comb autocorrelation (`scipy.fft`), envelope modulation, DCT cepstrum
  → 102 gain-invariant features.
* **Noise robustness:** clips corrupted with held-out ESC-50 noise at controlled SNR (−20…+20 dB);
  noise-augmented training vs clean-only training vs logistic regression.
* **Channel robustness:** random microphone EQ in training; tested against unseen filters.
* **Decision layer:** calibrated LightGBM → N-of-M alert debounce, tuned on validation streams for
  a false-alert budget, reported on unseen test streams.
* **Leakage control:** drones split by source recording; ESC-50 by fold (1-3 train / 4 val / 5 test).

Source & dashboard: GitHub `boyatomic83/Counter-UAS`.
Datasets: `amineipad/drone-sound-audio-detection`, `mmoreaux/environmental-sound-classification-50`.
"""),
         code("""
import os, sys
os.makedirs("cuas", exist_ok=True)
sys.path.insert(0, os.getcwd())
import lightgbm, scipy, sklearn, soundfile
print("lightgbm", lightgbm.__version__, "| scipy", scipy.__version__, "| sklearn", sklearn.__version__)
""")]
cells.append(md("## 1. Package source\nThe same code as the GitHub repo's `cuas/` package, written to disk so the notebook is self-contained."))
for m in MODULES:
    src = (ROOT / "cuas" / f"{m}.py").read_text()
    cells.append(code(f"%%writefile cuas/{m}.py\n{src}", hidden=True))

cells += [
    md("## 2. Run the pipeline\nTrains all models, runs the SNR sweep, channel-shift tests, calibration, hard-negative analysis, and validation/test perimeter streams. About 10 to 15 minutes on a Kaggle CPU."),
    code("""
import importlib, cuas.pipeline as P
importlib.reload(P)
metrics = P.run(out_dir="reports", model_dir="models")
"""),
    md("## 3. Robustness to noise"),
    code("""
import json, pandas as pd
from IPython.display import Image, display
pd.set_option("display.precision", 3)
rows = []
for k, sweep in metrics["snr_sweep"].items():
    for r in sweep:
        rows.append(dict(model=metrics["models"][k], snr=r["label"], auc=r["auc"],
                         tpr_at_1pct_fpr=r["tpr_at_1pct_fpr"], tpr=r["tpr"], fpr=r["fpr"]))
df = pd.DataFrame(rows)
display(df.pivot(index="snr", columns="model", values="auc").reindex([r["label"] for r in metrics["snr_sweep"]["lgbm_multi"]]))
display(Image("reports/figures/snr_robustness.png"))
display(Image("reports/figures/roc.png"))
"""),
    md("## 4. Robustness to microphone / channel changes"),
    code("""
display(pd.DataFrame(metrics["channel_shift"]).pivot(index="condition", columns="snr", values=["auc_lgbm_multi", "auc_lgbm_clean"]))
"""),
    md("## 5. False positives: which sounds fool the detector?"),
    code("""
display(pd.DataFrame(metrics["hard_negatives"]).head(15))
display(Image("reports/figures/hard_negatives.png"))
"""),
    md("## 6. Calibration and feature importance"),
    code("""
print("ECE raw %.3f -> calibrated %.3f" % (metrics["calibration"]["raw"]["ece"], metrics["calibration"]["calibrated"]["ece"]))
display(Image("reports/figures/calibration.png"))
display(Image("reports/figures/band_importance.png"))
display(pd.DataFrame(metrics["importance"]["top"]).head(12))
"""),
    md("## 7. Alerting on continuous perimeter streams\nOperating point chosen on validation streams, reported on unseen test streams."),
    code("""
print("operating point:", {k: metrics["operating_point"][k] for k in ("threshold", "n", "m", "detection_rate", "false_alerts_per_hour", "mean_latency_s")})
display(pd.DataFrame(metrics["stream"]["per_scenario"])[["title", "detected", "passes", "false_alerts", "mean_latency_s", "window_tpr"]])
display(pd.DataFrame(metrics["anomaly"]["per_scenario"]))
display(Image("reports/figures/alert_tradeoff.png"))
for k in metrics["stream"]["scenarios"]:
    display(Image(f"reports/figures/scenario_{k}.png"))
"""),
    md("## 8. Artifacts\n`reports/metrics.json`, `reports/replays/*.json` (dashboard replay feeds) and `models/cuas_bundle.joblib` are in this notebook's output. Copy them into the repo to drive the FastAPI dashboard."),
    code("""
import subprocess
print(subprocess.run(["bash", "-lc", "ls -la reports reports/replays reports/figures models"], capture_output=True, text=True).stdout)
"""),
]

nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
out = ROOT / "kaggle" / "counter-uas-acoustic-pipeline.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
