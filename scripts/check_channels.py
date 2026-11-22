
"""Check channel consistency across cleaned CHB-MIT recordings."""

import csv
import json
from collections import Counter
from pathlib import Path

CLEAN = Path("data/cleaned")
REPORT = Path("data/reports")
REPORT.mkdir(parents=True, exist_ok=True)

# read channel names
recordings = {}

for path in sorted(CLEAN.glob("chb*/*_metadata.json")):
    info = json.loads(path.read_text())
    recordings[path.stem] = tuple(info["channel_names"])

# count layouts and channels
montages = Counter(recordings.values())
channels = Counter(
    channel
    for names in recordings.values()
    for channel in set(names)
)

reference = montages.most_common(1)[0][0]

print("Total recordings:", len(recordings))
print("Unique channel layouts:", len(montages))
print("Most common layout:", montages[reference], "recordings")
print("Channels in common layout:", len(reference))

print("\nChannels in the most common layout:")
for i, channel in enumerate(reference, start=1):
    print(i, channel)

print("\nNumber of channels per recording:")
for count, total in sorted(Counter(
    len(names) for names in recordings.values()
).items()):
    print(count, "channels:", total, "recordings")

print("\nChannels present in every recording:")
common = set.intersection(
    *(set(names) for names in recordings.values())
)
print(sorted(common))
print("Total:", len(common))

with (REPORT / "channel_counts.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["channel", "recordings"])
    for channel, count in channels.most_common():
        writer.writerow([channel, count])

# save the recording audit
with (REPORT / "channel_audit.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "recording", "n_channels", "matches_common_layout",
        "missing_channels", "extra_channels"
    ])

    for name, names in recordings.items():
        writer.writerow([
            name,
            len(names),
            names == reference,
            ";".join(sorted(set(reference) - set(names))),
            ";".join(sorted(set(names) - set(reference)))
        ])

print("\nSaved: data/reports/channel_counts.csv")
print("Saved: data/reports/channel_audit.csv")
