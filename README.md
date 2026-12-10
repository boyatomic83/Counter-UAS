# Counter-UAS acoustic detection pipeline

Detect small drones from a single microphone against cluttered perimeter background, measure how
detection degrades as noise rises, and turn per-second confidences into operator alerts with a
known false-alarm cost. Signal processing in `scipy`, models in LightGBM, and a FastAPI + WebSocket
backend driving a live ops dashboard.

![Live ops view](docs/dashboard-live.png)

## Results (full run on Kaggle)

All numbers come from the Kaggle run of `kaggle/counter-uas-acoustic-pipeline.ipynb` (CPU, 10.4 min)
and are on **held-out data**: drone recordings the model never saw and ESC-50 fold 5, which is
never used for training, validation or noise injection during training.

**Clip level, ROC AUC vs. SNR** (noise = unseen ESC-50 clutter mixed at that SNR, identical for every model)

| SNR | clean | +20 | +10 | +5 | 0 | −5 | −10 | −15 | −20 |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM, noise + channel augmented | 0.986 | 0.982 | 0.976 | 0.960 | **0.940** | **0.901** | **0.815** | 0.740 | 0.630 |
| LightGBM, clean training only | 0.988 | 0.986 | 0.983 | 0.959 | 0.914 | 0.833 | 0.737 | 0.700 | 0.612 |
| Logistic regression, augmented | 0.969 | 0.966 | 0.957 | 0.947 | 0.915 | 0.868 | 0.822 | 0.743 | 0.642 |

Detection rate at a fixed 1% false-positive rate, augmented vs clean-trained: 57% vs 40% at 0 dB,
38% vs 22% at −5 dB. Noise-augmented training costs 0.002 AUC on clean audio and gains 7–8 AUC
points at −5 and −10 dB.

**Robustness to an unseen microphone / channel** (ROC AUC at 0 dB SNR)

| Channel | augmented | clean-trained |
|---|---|---|
| as recorded | 0.934 | 0.912 |
| high-pass 200 Hz | 0.918 | 0.838 |
| low-pass 4 kHz | 0.906 | 0.739 |
| band-pass 300 Hz – 3.4 kHz (radio/phone) | 0.866 | 0.714 |

**Alert level, on continuous simulated perimeter streams.** The rule is picked on separate
validation streams to maximise detection under a 2 false-alerts/hour budget, then reported on
test streams:

| | |
|---|---|
| Operating point | P(drone) ≥ 0.85 in 2 of 3 windows (0.5 s hop) |
| Drone passes detected | **9 / 9** (approach from −25 dB, peaks between +12 and −10 dB) |
| False alerts | **2.1 per hour** of drone-free audio (vs 21/h raw threshold crossings without debounce) |
| Mean time to alert | 20 s from the start of an approach (the drone is inaudible for the first part of it) |
| Compute | 3.9 ms per 1 s window for features + 0.05 ms for the models, on one CPU core |

| Scenario | detected | false alerts | latency | site-anomaly AUC |
|---|---|---|---|---|
| Quiet perimeter (rural, night) | 3/3 | 0 | 15 s | 0.85 |
| Urban gate (traffic & sirens) | 3/3 | 0 | 15 s | 0.53 |
| Industrial yard (chainsaws, engines, helicopter) | 3/3 | 1 | 31 s | 0.44 |

Other results: Bebop vs Mambo type accuracy 94% clean, 84% at 0 dB. Platt calibration lowers
ECE from 0.096 to 0.072.

![Evaluation view](docs/dashboard-eval.png)

### Findings worth knowing

* **A dataset shortcut, found and removed.** The first model's most important feature was
  relative energy at 60–74 Hz. The drone recordings carry about half their energy below 100 Hz
  (recording-chain rumble); ESC-50 does not. High-passing test audio at 200 Hz dropped that model's
  AUC from 0.99 to 0.85. The pipeline now applies a 100 Hz high-pass front end (standard
  wind-rumble rejection on field sensors) and randomises the channel response during training. The
  channel-shift table above tracks this.
* **Noise augmentation trades confusers.** It halves vacuum-cleaner (30% → 15%) and insect
  (12.5% → 5%) false positives, but small engines get worse: **chainsaw** clips (harmonic
  engine whine, like a rotor) go from 15% to 47% flagged on clean clips, **engine** from 2.5% to 25%.
  Rain stays at 25%. Helicopters are never flagged by either model. Hard-negative mining on
  small-engine tools is the obvious next step.
* **Debounce does most of the false-alarm work.** At the same 0.85 threshold, requiring 2 of 3
  windows cuts false alerts from 18.6/h to 2.1/h (about 9×) with no missed passes; 3 of 5 reaches
  0/h but misses one of nine passes.
* **Label-free anomaly detection is weak in clutter.** A per-sensor rolling baseline flags drones
  at a quiet site (AUC 0.85) but not where the background itself changes every few seconds (0.44 to
  0.53). It ships as a secondary channel for unknown platforms, not as the detector.

## How it works

```
1 s windows @16 kHz (0.5 s hop)
   │  100 Hz high-pass, unit-RMS normalisation
   ▼
scipy features (102, gain-invariant)
   • STFT (64 ms Hann, 16 ms hop) → 24 log-spaced band energies (mean, std)
   • spectral centroid / bandwidth / roll-off / flatness / flux / entropy
   • harmonic comb: autocorrelation of the whitened log spectrum (scipy.fft), f0, peak count
   • envelope modulation spectrum (2–20 / 20–80 / 80–250 Hz), stationarity
   • DCT cepstrum of the log-mel spectrum, waveform stats, energy dynamics
   ▼
LightGBM detector ─ Platt calibration ─► P(drone)
LightGBM type head ───────────────────► Bebop / Mambo
site baseline (rolling median/MAD) ───► anomaly score
   ▼
N-of-M alert engine (hysteresis) ─► FastAPI + SQLite ─► WebSocket ─► dashboard
```

**Training data.** Drone clips (1,332, 1 s) and background from the same dataset (ESC-50's 2,000
clips sliced into 1 s pieces, plus a few noise recordings). Each training clip is used clean, plus 3 copies (drones) or 1 copy (background) mixed with
ESC-50 fold 1–3 noise at a random SNR in −15…+20 dB and coloured with a random channel
(high-pass, low-pass, tilt). Clutter-only windows are added as extra negatives: 12,408 training
windows in total.

**Leakage control.** Drones are split by source recording, so slices of one recording never
straddle splits. Every ESC-50-derived sound (negatives and injected noise) follows the ESC-50
folds: 1–3 train, 4 validation (calibration, thresholds, operating point), 5 test.

**Perimeter streams.** Nine-minute scenarios chain clutter clips (with level jitter and a pink
sensor floor) and add drone passes whose SNR follows an approach, closest-point, depart profile. A
40-minute clutter-only stream per split tightens the false-alarm estimate. Validation streams use
validation audio only; test streams use test audio only.

## Dashboard

`uvicorn backend.app:app` serves the dashboard at `http://localhost:8000`. Out of the box it
replays the three **test** scenarios from `reports/replays/` as three live sensors.

* **Live ops.** Sensor cards (state badge, P(drone), anomaly, level, likely type), a 2-minute
  confidence timeline with threshold, replay ground truth and raised alerts, a spectrogram
  waterfall, the anomaly trace, and an alert feed with acknowledge.
* **Alert rule.** Change the threshold or N-of-M live (the server's alert engines retune
  instantly). The panel shows what that rule achieved on the held-out test streams.
* **Model evaluation.** Every chart from the run, with hover tooltips and a table view: SNR
  curves, alert trade-off, ROC, calibration, top confusers, band importance, channel shift, type
  accuracy, per-scenario table.
* **Alert log.** Filters and CSV export. Re-triggers within 15 s on the same sensor are correlated
  into one alert, so one drone pass pages the operator once.
## Quick start

```bash
pip install -r requirements.txt

# 1) dashboard only: uses the committed model + Kaggle-run reports
uvicorn backend.app:app --port 8000
# open http://localhost:8000

# 2) re-train / re-evaluate locally (datasets from Kaggle; the loader searches ./data, ~/data, /kaggle/input or $CUAS_DATA)
kaggle datasets download -d amineipad/drone-sound-audio-detection -p data/drone --unzip
kaggle datasets download -d mmoreaux/environmental-sound-classification-50 -p data/esc50 --unzip
python -m cuas.pipeline              # full run, writes models/ and reports/
python -m cuas.pipeline --quick      # ~2 min smoke run

# 3) feed the dashboard like a field sensor (any WAV file, any sample rate)
python -m cuas.replay --wav my_recording.wav --sensor WEST-MAST --speed 4

# tests
pytest -q
```

### Running on Kaggle

`kaggle/counter-uas-acoustic-pipeline.ipynb` is self-contained: it writes the `cuas` package with
`%%writefile` cells (no internet needed) and runs the full pipeline on the two attached datasets.
Regenerate it after changing the package with `python kaggle/build_notebook.py`, then push with
`kaggle kernels push -p kaggle/`. Copy the kernel's `reports/` and `models/` outputs into the repo
to update the dashboard.

## Repository layout

```
cuas/                 signal-processing + ML package
  config.py           sample rate, windows, bands, SNR grid, fold split
  data.py             dataset discovery, leakage-safe manifests, audio loading, noise bank
  features.py         scipy STFT / FFT / DCT feature extractor (102 features)
  augment.py          SNR mixing, channel augmentation, perimeter scenario synthesis
  models.py           calibrated LightGBM detector, type classifier, site-adaptive anomaly
  alerts.py           N-of-M alert engine with hysteresis
  evaluate.py         per-SNR metrics, ROC, calibration, stream (alert-level) metrics
  stream.py           sliding-window inference + dashboard replay export
  pipeline.py         end-to-end train / evaluate / export
  plots.py            report figures
  replay.py           sensor emulator -> backend ingest API
backend/              FastAPI + SQLite + WebSocket (alert engine runs server-side)
frontend/             dependency-free dashboard (HTML/CSS/JS, canvas charts)
kaggle/               notebook builder, notebook, kernel metadata
reports/              metrics.json, figures, replay feeds (from the Kaggle run)
models/               trained bundle (joblib)
tests/                unit + API tests
```

## Backend API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/ingest` | push per-window detections `{windows:[{sensor_id, p_drone, p_mambo?, anomaly?, level_db?, spec?}]}` |
| `GET/PUT` | `/api/config` | read / change the live alert rule `{threshold, n, m}` |
| `GET` | `/api/alerts`, `/api/alerts.csv` | alert log (filters: `sensor`, `status`) / CSV export |
| `POST` | `/api/alerts/{id}/ack` | acknowledge an alert |
| `GET` | `/api/detections`, `/api/recent`, `/api/sensors`, `/api/stats` | detection history, live buffers, sensor state, KPIs |
| `GET` | `/api/metrics` | offline evaluation (reports/metrics.json) |
| `POST` | `/api/sim/start`, `/api/sim/stop`, `/api/sim/speed`, `/api/reset` | replay simulator control |
| `WS` | `/ws` | live push of windows, alert start/update, rule changes |

## Limitations (read before quoting numbers)

* **Two small drones, one recording campaign.** Bebop and Mambo, recorded indoors. Larger
  platforms, fixed-wing UAS and different rotor counts are not represented; expect domain shift.
* **Simulated perimeter streams.** Scenarios are synthesised from held-out clips and noise at
  controlled SNR. They test the decision layer honestly, but they are not field recordings.
* **False-alert rates come from about an hour of drone-free test audio.** One extra false alert
  moves the per-hour figure noticeably. Field validation needs days of site audio.
* **The anomaly channel is weak in heavy clutter** (see the per-scenario table). Treat it as a
  fallback for unknown platforms, not a detector.
* **Single microphone.** No direction finding or tracking. A real system fuses arrays (TDOA), RF
  and EO/IR; the ingest API is the hook for that.
