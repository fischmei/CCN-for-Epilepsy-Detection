
"""Create a 23-channel STFT spectrogram from one EEG window."""

import csv
from pathlib import Path

import mne
import numpy as np
from scipy.signal import stft

DATA = Path("data")
OUTPUT = DATA / "spectrograms"
OUTPUT.mkdir(parents=True, exist_ok=True)

# fixed channel order
channels = (
    DATA / "reports/reference_channels.txt"
).read_text().splitlines()

with (DATA / "splits/train/windows_23ch.csv").open() as f:
    windows = list(csv.DictReader(f))

# pick a seizure window
window = next(row for row in windows if int(row["label"]) == 1)

raw = mne.io.read_raw_fif(
    window["fif"],
    preload=False,
    verbose="ERROR"
)

sfreq = raw.info["sfreq"]
start = int(float(window["start_sec"]) * sfreq)
end = int(float(window["end_sec"]) * sfreq)

# take a 10-second window
eeg = raw.get_data(
    picks=channels,
    start=start,
    stop=end
)

assert eeg.shape == (23, int(10 * sfreq))

# volts to microvolts
eeg = eeg * 1e6

# make spectrogram
freqs, times, Z = stft(
    eeg,
    fs=sfreq,
    nperseg=256,
    noverlap=128,
    boundary=None,
    padded=False,
    axis=-1
)

mask = (freqs >= 0.5) & (freqs <= 40)

spectrogram = np.log10(
    np.abs(Z[:, mask, :]) ** 2 + 1e-12
).astype(np.float32)

np.save(OUTPUT / "example_seizure.npy", spectrogram)

print("Recording:", window["recording"])
print("Window:", window["start_sec"], "-", window["end_sec"], "seconds")
print("Ground truth:", window["label"])
print("EEG shape:", eeg.shape)
print("Spectrogram shape:", spectrogram.shape)
print("Saved: data/spectrograms/example_seizure.npy")
