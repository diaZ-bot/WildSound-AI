
import csv
import hashlib
from pathlib import Path

import av

# Dataset locations
AUDIO_DIR = Path("data/xeno_canto/audio")
REPORT_FILE = Path("data/xeno_canto/dataset_report.csv")

# Supported audio formats
EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".m4a"
}


def get_hash(path):
    """Generate a unique hash for duplicate detection."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def verify_audio(path):
    """Check whether an audio file can be decoded."""

    try:
        container = av.open(str(path))
        streams = container.streams.audio

        if not streams:
            container.close()
            return False, 0, "No audio stream"

        stream = streams[0]
        sample_rate = stream.sample_rate or 0

        # Decode the complete recording
        frame_count = 0

        for frame in container.decode(stream):
            frame_count += 1

        duration = (
            float(container.duration) / av.time_base
            if container.duration else 0
        )

        container.close()

        if frame_count == 0:
            return False, duration, "No audio frames"

        return True, duration, f"OK ({sample_rate} Hz)"

    except Exception as error:
        return False, 0, str(error)


def main():

    if not AUDIO_DIR.exists():
        print("Audio folder not found:", AUDIO_DIR)
        return

    files = [
        path
        for path in AUDIO_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    ]

    print(f"\nFound {len(files)} audio files.")
    print("Starting verification...\n")

    seen_hashes = {}
    report = []

    for index, path in enumerate(files, start=1):

        valid, duration, message = verify_audio(path)

        digest = get_hash(path)
        duplicate_of = seen_hashes.get(digest, "")

        if not duplicate_of:
            seen_hashes[digest] = str(path)

        report.append({
            "filename": path.name,
            "species_folder": path.parent.name,
            "relative_path": str(path),
            "valid": valid,
            "duration_seconds": round(duration, 2),
            "status": message,
            "duplicate_of": duplicate_of
        })

        print(
            f"[{index}/{len(files)}] "
            f"{path.name}: {message}"
        )

    # Save verification report
    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "filename",
        "species_folder",
        "relative_path",
        "valid",
        "duration_seconds",
        "status",
        "duplicate_of"
    ]

    with REPORT_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(report)

    # Calculate summary
    valid_count = sum(
        item["valid"] for item in report
    )

    duplicate_count = sum(
        bool(item["duplicate_of"])
        for item in report
    )

    print("\n========== DATASET SUMMARY ==========")
    print("Total recordings:", len(files))
    print("Valid recordings:", valid_count)
    print("Invalid recordings:", len(files) - valid_count)
    print("Exact duplicates:", duplicate_count)

    print("\nReport saved to:", REPORT_FILE)


if __name__ == "__main__":
    main()
