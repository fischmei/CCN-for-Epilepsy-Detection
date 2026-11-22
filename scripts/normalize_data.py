
"""Calculate STFT normalization statistics from training data."""

import random
from pathlib import Path

import numpy as np
from eeg_dataset import EEGDataset

train_data = EEGDataset("train")

# sample training windows
random.seed(42)
indices = random.sample(
    range(len(train_data)),
    min(5000, len(train_data))
)

total = 0
sums = np.zeros(23, dtype=np.float64)
sums_sq = np.zeros(23, dtype=np.float64)

for i, index in enumerate(indices):
    x, _ = train_data[index]
    x = x.numpy().astype(np.float64)

    # track stats per channel
    sums += x.sum(axis=(1, 2))
    sums_sq += (x ** 2).sum(axis=(1, 2))
    total += x.shape[1] * x.shape[2]

    if (i + 1) % 500 == 0:
        print(f"Processed {i + 1}/{len(indices)} windows")

mean = sums / total
std = np.sqrt(np.maximum(sums_sq / total - mean ** 2, 0))
std = np.maximum(std, 1e-6)

output = Path("data/reports/normalization.npz")
np.savez(output, mean=mean, std=std)

print("\nMean:", mean)
print("Standard deviation:", std)
print("Saved:", output)
