
"""Keep recordings with the same 23 EEG channels."""

import csv
import json
from collections import Counter
from pathlib import Path

DATA = Path("data")
CLEAN = DATA / "cleaned"
SPLITS = DATA / "splits"

# pick the most common layout
layouts = Counter(
    tuple(json.loads(path.read_text())["channel_names"])
    for path in CLEAN.glob("chb*/*_metadata.json")
)

reference = layouts.most_common(1)[0][0]
assert len(reference) == 23

# save the channel order
with (DATA / "reports/reference_channels.txt").open("w") as f:
    f.write("\n".join(reference) + "\n")

# find recordings with all 23 channels
compatible = set()

for path in CLEAN.glob("chb*/*_metadata.json"):
    channels = json.loads(path.read_text())["channel_names"]

    if set(reference).issubset(channels):
        case = path.parent.name
        recording = path.name.removesuffix("_metadata.json") + ".edf"
        compatible.add((case, recording))

print("Compatible recordings:", len(compatible))

# filter each split
for split in ("train", "val", "test"):
    path = SPLITS / split / "windows.csv"

    with path.open() as f:
        rows = list(csv.DictReader(f))

    selected = [
        row for row in rows
        if (row["case"], row["recording"]) in compatible
    ]

    # save a separate csv
    output = SPLITS / split / "windows_23ch.csv"

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(selected)

    counts = Counter(int(row["label"]) for row in selected)
    removed = Counter(
        int(row["label"]) for row in rows
        if (row["case"], row["recording"]) not in compatible
    )

    print(f"\n{split.upper()}")
    print("Windows kept:", len(selected))
    print("Non-seizure:", counts[0])
    print("Seizure:", counts[1])
    print("Windows excluded:", sum(removed.values()))
    print("Seizure windows excluded:", removed[1])

    if counts[1] == 0:
        raise ValueError(f"No seizure windows left in {split}")

print("\nSaved 23-channel datasets.")
