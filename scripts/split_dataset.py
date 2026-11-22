
"""Split labeled EEG windows by patient."""

import csv
import random
from collections import Counter
from pathlib import Path

DATA = Path("data")
OUTPUT = DATA / "splits"

with (DATA / "windows/window_manifest.csv").open() as f:
    windows = list(csv.DictReader(f))

patients = sorted({row["patient"] for row in windows})

# split by patient
random.seed(42)
random.shuffle(patients)

n_train = int(len(patients) * 0.70)
n_val = int(len(patients) * 0.15)

splits = {
    "train": patients[:n_train],
    "val": patients[n_train:n_train + n_val],
    "test": patients[n_train + n_val:]
}

assert not set(splits["train"]) & set(splits["val"])
assert not set(splits["train"]) & set(splits["test"])
assert not set(splits["val"]) & set(splits["test"])

# save windows by split
for name, group in splits.items():
    folder = OUTPUT / name
    folder.mkdir(parents=True, exist_ok=True)

    subset = [row for row in windows if row["patient"] in group]

    with (folder / "windows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=windows[0].keys())
        writer.writeheader()
        writer.writerows(subset)

    # link the cleaned eeg
    cases = {row["case"] for row in subset}

    for case in cases:
        source = (DATA / "cleaned" / case).resolve()
        link = folder / case

        if not link.exists() and not link.is_symlink():
            link.symlink_to(source, target_is_directory=True)

    counts = Counter(int(row["label"]) for row in subset)

    print(f"\n{name.upper()}")
    print("Patients:", len(group))
    print("Total windows:", len(subset))
    print("Non-seizure:", counts[0])
    print("Seizure:", counts[1])

    if counts[1] == 0:
        raise ValueError(f"No seizure windows in {name}")

with (OUTPUT / "patient_assignments.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["patient", "split"])

    for name, group in splits.items():
        for patient in group:
            writer.writerow([patient, name])

print("\nPatient-independent split completed.")
