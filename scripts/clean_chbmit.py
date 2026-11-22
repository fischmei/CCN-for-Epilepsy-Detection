
#!/usr/bin/env python3
"""Clean CHB-MIT EEG recordings using FACETpy."""

import argparse
import json
from pathlib import Path

import facet
import mne
import numpy as np
from facet import BandPassFilter, ProcessingContext


RAW_DIR = Path("data/raw/chbmit")
CLEAN_DIR = Path("data/cleaned")


def get_recordings():
    """Use the official CHB-MIT recording manifest."""
    manifest = RAW_DIR / "RECORDS"

    if not manifest.exists():
        raise FileNotFoundError(manifest)

    recordings = []

    for line in manifest.read_text().splitlines():
        name = line.strip().removeprefix("./")

        if not name.lower().endswith(".edf"):
            continue

        relative = Path(name)

        if (
            relative.is_absolute()
            or ".." in relative.parts
            or len(relative.parts) != 2
        ):
            raise ValueError(f"Invalid manifest entry: {name}")

        recordings.append(relative)

    return recordings


def clean_recording(relative, overwrite=False):
    """Apply FACETpy filtering and save the cleaned EEG."""

    source = RAW_DIR / relative
    output_dir = CLEAN_DIR / relative.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    output = output_dir / f"{relative.stem}_clean_raw.fif"
    metadata_file = output_dir / f"{relative.stem}_metadata.json"

    if output.exists() and metadata_file.exists() and not overwrite:
        print(f"SKIP: {relative}")
        return

    if (output.exists() != metadata_file.exists()) and not overwrite:
        raise RuntimeError(
            f"Incomplete output for {relative}. "
            "Inspect existing files before using --overwrite."
        )

    print(f"\nCleaning: {relative}", flush=True)

    raw = mne.io.read_raw_edf(
        source,
        preload=True,
        verbose="ERROR",
    )

    original_channels = list(raw.ch_names)
    original_samples = int(raw.n_times)
    sfreq = float(raw.info["sfreq"])

    if not np.isclose(sfreq, 256.0):
        raise ValueError(f"Unexpected sampling rate: {sfreq}")

    original_date = raw.info["meas_date"]

    # band-pass filter
    processor = BandPassFilter(
        l_freq=0.5,
        h_freq=40.0,
        picks="eeg",
        method="fir",
        phase="zero",
    )

    context = ProcessingContext(raw=raw)
    cleaned_context = processor.process(context)
    cleaned = cleaned_context.get_raw()

    # check the filtered eeg
    if cleaned.n_times != original_samples:
        raise RuntimeError("Sample count changed.")

    if cleaned.ch_names != original_channels:
        raise RuntimeError("Channel order changed.")

    if not np.isfinite(cleaned.get_data()).all():
        raise RuntimeError("Non-finite EEG samples detected.")

    # clear dates that fif may reject
    cleaned.set_meas_date(None)

    # check the temp file before saving
    temporary = output_dir / f"{relative.stem}_pending_raw.fif"

    if temporary.exists():
        raise RuntimeError(
            f"Temporary file already exists: {temporary}"
        )

    try:
        cleaned.save(temporary, verbose="ERROR")

        check = mne.io.read_raw_fif(
            temporary,
            preload=False,
            verbose="ERROR",
        )

        if (
            check.n_times != original_samples
            or check.ch_names != original_channels
        ):
            raise RuntimeError("Saved FIF verification failed.")

        metadata = {
            "source": str(source),
            "output": str(output),
            "case": relative.parent.name,
            "facetpy_version": facet.__version__,
            "mne_version": mne.__version__,
            "sampling_rate_hz": sfreq,
            "duration_seconds": float(original_samples / sfreq),
            "n_samples": original_samples,
            "n_channels": len(original_channels),
            "channel_names": original_channels,
            "original_meas_date": (
                original_date.isoformat()
                if original_date is not None
                else None
            ),
            "filter": {
                "type": "FACETpy BandPassFilter",
                "highpass_hz": 0.5,
                "lowpass_hz": 40.0,
                "method": "fir",
                "phase": "zero",
            },
            "montage_harmonized": False,
            "seizure_labels_generated": False,
        }

        json_text = json.dumps(metadata, indent=2)

        temporary.replace(output)
        metadata_file.write_text(json_text)

    finally:
        if temporary.exists():
            temporary.unlink()

    print(f"SAVED: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="CHB-MIT cleaning using FACETpy"
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", type=str)
    group.add_argument("--all", action="store_true")

    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()

    recordings = get_recordings()

    print(f"Official recordings: {len(recordings)}")

    missing = [
        p for p in recordings
        if not (RAW_DIR / p).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} official recordings missing: {missing[:5]}"
        )

    if args.case:
        recordings = [
            p for p in recordings
            if p.parent.name == args.case
        ]

    if not recordings:
        raise ValueError("No recordings selected.")

    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be positive")
        recordings = recordings[:args.limit]

    successful = 0
    failed = 0

    for relative in recordings:
        if args.dry_run:
            print(f"WOULD PROCESS: {relative}")
            continue

        try:
            clean_recording(relative, args.overwrite)
            successful += 1
        except Exception as error:
            failed += 1
            print(f"ERROR: {relative}: {error}", flush=True)

    print(f"\nProcessed/skipped: {successful}")
    print(f"Failed: {failed}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
