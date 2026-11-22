
"""Prepare 10-second seizure/non-seizure labels for CHB-MIT."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

RAW = Path("data/raw/chbmit")
CLEAN = Path("data/cleaned")
OUTPUT = Path("data/windows/window_manifest.csv")
REPORT = Path("data/reports/class_balance.csv")

WINDOW_SIZE = 10


def read_seizures(summary):
    """Read seizure start/end times from a CHB-MIT summary."""
    seizures = {}
    recording = None
    start = None
    expected = None

    for line in summary.read_text().splitlines():
        line = line.strip()

        if line.startswith("File Name:"):
            if recording is not None and len(seizures[recording]) != expected:
                raise ValueError(f"Seizure count mismatch: {recording}")

            recording = line.split(":", 1)[1].strip()
            seizures[recording] = []
            expected = None
            start = None

        elif line.startswith("Number of Seizures in File:"):
            expected = int(line.split(":", 1)[1].strip())

        elif re.match(r"Seizure(?: \d+)? Start Time:", line):
            start = float(re.search(r"[\d.]+(?=\s+seconds?)", line).group())

        elif re.match(r"Seizure(?: \d+)? End Time:", line):
            end = float(re.search(r"[\d.]+(?=\s+seconds?)", line).group())
            if start is None or end <= start:
                raise ValueError(f"Invalid seizure interval: {recording}")
            seizures[recording].append((start, end))
            start = None

    if recording is not None and len(seizures[recording]) != expected:
        raise ValueError(f"Seizure count mismatch: {recording}")

    return seizures


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    recordings = [
        Path(line.strip().removeprefix("./"))
        for line in (RAW / "RECORDS").read_text().splitlines()
        if line.strip().endswith(".edf")
    ]

    positive_recordings = {
        line.strip().removeprefix("./")
        for line in (RAW / "RECORDS-WITH-SEIZURES").read_text().splitlines()
        if line.strip().endswith(".edf")
    }

    counts = Counter()

    with OUTPUT.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "patient", "case", "recording", "fif",
            "start_sec", "end_sec", "overlap_sec", "label"
        ])

        for case_dir in sorted(RAW.glob("chb[0-9][0-9]")):
            if not case_dir.is_dir():
                continue

            case = case_dir.name
            summary = case_dir / f"{case}-summary.txt"
            annotations = read_seizures(summary)

            # same patient in chb01 and chb21
            patient = "chb01" if case == "chb21" else case

            for path in recordings:
                if path.parent.name != case:
                    continue

                recording = path.name

                # summaries can skip seizure-free recordings
                if recording not in annotations:
                    if str(path) in positive_recordings:
                        raise ValueError(
                            f"Missing seizure annotation: {path}"
                        )
                    annotations[recording] = []

                stem = path.stem
                fif = CLEAN / case / f"{stem}_clean_raw.fif"
                metadata = CLEAN / case / f"{stem}_metadata.json"

                if not fif.exists():
                    raise FileNotFoundError(fif)

                info = json.loads(metadata.read_text())
                duration = float(info["duration_seconds"])
                seizures = annotations[recording]

                if any(a < 0 or b > duration + 1 / 256 for a, b in seizures):
                    raise ValueError(
                        f"Seizure outside recording: {path}"
                    )

                # make 10-second windows
                for i in range(int(duration // WINDOW_SIZE)):
                    start = i * WINDOW_SIZE
                    end = start + WINDOW_SIZE

                    overlap = sum(
                        max(0, min(end, b) - max(start, a))
                        for a, b in seizures
                    )

                    # any overlap counts as a seizure
                    label = int(overlap > 0)

                    writer.writerow([
                        patient, case, recording, str(fif),
                        start, end, overlap, label
                    ])

                    counts[case, label] += 1

    with REPORT.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "non_seizure", "seizure"])

        for case in sorted({c for c, _ in counts}):
            writer.writerow([
                case, counts[case, 0], counts[case, 1]
            ])

    print("Recordings:", len(recordings))
    print("Total windows:", sum(counts.values()))
    print("Non-seizure:", sum(
        n for (case, label), n in counts.items() if label == 0
    ))
    print("Seizure:", sum(
        n for (case, label), n in counts.items() if label == 1
    ))
    print("Saved:", OUTPUT)
    print("Saved:", REPORT)


if __name__ == "__main__":
    main()
