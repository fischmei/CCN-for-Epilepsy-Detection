
"""PyTorch dataset for CHB-MIT EEG spectrograms."""

import csv
from functools import lru_cache
from pathlib import Path

import mne
import numpy as np
import torch
from scipy.signal import stft
from torch.utils.data import Dataset, DataLoader


# cache open recordings
@lru_cache(maxsize=4)
def load_eeg(path):
    return mne.io.read_raw_fif(
        path, preload=False, verbose="ERROR"
    )


class EEGDataset(Dataset):
    def __init__(self, split, augment=False):
        self.split = split
        self.augment = augment and split == "train"
        path = Path(f"data/splits/{split}/windows_23ch.csv")

        with path.open() as f:
            self.windows = list(csv.DictReader(f))

        # fixed channel order
        self.channels = Path(
            "data/reports/reference_channels.txt"
        ).read_text().splitlines()

	# load train stats
        stats = np.load("data/reports/normalization.npz")

        self.mean = stats["mean"][:, None, None]
        self.std = stats["std"][:, None, None]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        window = self.windows[index]

        raw = load_eeg(window["fif"])
        sfreq = raw.info["sfreq"]

        start = round(float(window["start_sec"]) * sfreq)
        end = round(float(window["end_sec"]) * sfreq)

        eeg = raw.get_data(
            picks=self.channels,
            start=start,
            stop=end
        )

        if eeg.shape != (23, round(10 * sfreq)):
            raise ValueError(f"Unexpected EEG shape: {eeg.shape}")

        eeg = eeg * 1e6  # volts to microvolts

        # make spectrogram
        freqs, times, spectrum = stft(
            eeg,
            fs=sfreq,
            window="hann",
            nperseg=256,
            noverlap=128,
            boundary=None,
            padded=False,
            axis=-1
        )

        mask = (freqs >= 0.5) & (freqs <= 40)

        spectrogram = np.log10(
            np.abs(spectrum[:, mask, :]) ** 2 + 1e-12
        ).astype(np.float32)

        spectrogram = (
            (spectrogram - self.mean) / self.std
        ).astype(np.float32)
	
	# shift seizure windows in time
        if (
            self.augment
            and int(window["label"]) == 1
            and float(window["overlap_sec"]) >= 5
        ):
            shift = np.random.randint(-1, 2)

            if shift > 0:
                spectrogram[:, :, 1:] = spectrogram[:, :, :-1].copy()
                spectrogram[:, :, 0] = 0

            elif shift < 0:
                spectrogram[:, :, :-1] = spectrogram[:, :, 1:].copy()
                spectrogram[:, :, -1] = 0

        x = torch.from_numpy(spectrogram.copy())
        y = torch.tensor(int(window["label"]), dtype=torch.long)

        return x, y


if __name__ == "__main__":

    train_data = EEGDataset("train")
    val_data = EEGDataset("val")
    test_data = EEGDataset("test")

    print("Training windows:", len(train_data))
    print("Validation windows:", len(val_data))
    print("Testing windows:", len(test_data))

    train_loader = DataLoader(
        train_data, batch_size=16, shuffle=True
    )

    val_loader = DataLoader(
        val_data, batch_size=16, shuffle=False
    )

    test_loader = DataLoader(
        test_data, batch_size=16, shuffle=False
    )

    # check one batch
    x, y = next(iter(train_loader))

    print("\nBatch spectrogram shape:", x.shape)
    print("Batch labels shape:", y.shape)
    print("Labels:", y.tolist())
    print("Spectrogram contains NaNs:", torch.isnan(x).any().item())
