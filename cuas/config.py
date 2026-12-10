"""Shared constants for the pipeline."""

SR = 16_000                 # working sample rate (Hz)
WIN_S = 1.0                 # analysis window (s)
HOP_S = 0.5                 # stream hop (s) -> 2 decisions / second
WIN = int(SR * WIN_S)
HOP = int(SR * HOP_S)

# STFT used by the feature extractor
N_FFT = 1024                # 64 ms
STFT_HOP = 256              # 16 ms

# Front-end high-pass (Hz). Field sensors reject wind / handling rumble below ~100 Hz.
# It also removes a dataset shortcut: the drone recordings carry ~50% of their energy
# below 100 Hz (recording-chain rumble), which a model happily learns instead of rotors.
HPF_HZ = 100.0

# Log-spaced analysis bands (Hz) for band-energy features
N_BANDS = 24
BAND_FMIN = 100.0
BAND_FMAX = 7_900.0

# Mel display spectrogram (dashboard waterfall)
N_MELS_DISPLAY = 48
DISPLAY_SUBFRAMES = 4       # columns per window sent to the dashboard

# SNR grid for the robustness sweep (dB). None = clean clip, no added noise.
SNR_GRID = [None, 20, 10, 5, 0, -5, -10, -15, -20]

# Multi-condition training: SNRs sampled uniformly from this range
TRAIN_SNR_RANGE = (-15.0, 20.0)

# ESC-50 folds -> split. ESC-50 is both the not-drone pool (sliced into the
# drone dataset's "unknown" folder) and the noise bank, so splitting by fold
# keeps test clutter unseen during training.
ESC_FOLDS = {"train": (1, 2, 3), "val": (4,), "test": (5,)}

# Realistic confusers for perimeter sensing: mechanical / rotor / engine sounds
HARD_NEGATIVE_CATEGORIES = [
    "helicopter", "airplane", "chainsaw", "engine", "hand_saw",
    "vacuum_cleaner", "washing_machine", "train", "car_horn", "siren",
    "insects", "wind",
]

# Outdoor / mechanical categories used as the background noise bank
NOISE_CATEGORIES = [
    "rain", "sea_waves", "crackling_fire", "crickets", "chirping_birds",
    "wind", "thunderstorm", "insects", "helicopter", "chainsaw", "siren",
    "car_horn", "engine", "train", "airplane", "hand_saw", "church_bells",
    "dog", "crow", "footsteps", "rooster", "vacuum_cleaner",
    "washing_machine", "pouring_water", "water_drops", "fireworks",
]

SEED = 1337
