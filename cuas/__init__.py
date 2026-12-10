"""Counter-UAS acoustic detection pipeline.

Signal processing (scipy.fft / STFT / band energies) + gradient-boosted
classifiers, noise-robustness evaluation, alert logic, and a replay feed
for the FastAPI dashboard backend.
"""

__version__ = "0.1.0"
