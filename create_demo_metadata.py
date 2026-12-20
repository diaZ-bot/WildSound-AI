
import csv
import re
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent

AUDIO_DIR = ROOT / "demo_dataset" / "audio"
SOURCE_CSV = ROOT / "data" / "xeno_canto" / "audio" / "metadata.csv"
OUTPUT_CSV = ROOT / "demo_dataset" / "metadata.csv"
REPORT_CSV = ROOT / "demo_dataset" / "unmatched_files.csv"

EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}


def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def get_xc_id(filename):
    match = re.search(r"XC[-_ ]?(\d+)", filename, re.I)
    return match.group(1) if match else None


def main():
    with SOURCE_CSV.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    by_id = {
        str(r["id"]).strip(): r
        for r in rows if r.get("id")
    }

    audio_files = [
        p for p in AUDIO_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    if len(audio_files) != 50:
        raise RuntimeError(f"Expected 50 files, found {len(audio_files)}")

    matched = []
    unmatched = []
    used_ids = set()

    for audio in audio_files:
        xc_id = get_xc_id(audio.name)
        candidate = by_id.get(xc_id) if xc_id else None

        if candidate and xc_id not in used_ids:
            matched.append((audio, candidate))
            used_ids.add(xc_id)
            continue

        name = normalize(audio.stem)
        possible = []

        for row in rows:
            rid = str(row.get("id", "")).strip()
            if not rid or rid in used_ids:
                continue

            searchable = normalize(
                " ".join([
                    row.get("en", ""),
                    row.get("gen", ""),
                    row.get("sp", ""),
                    row.get("rec", ""),
                    row.get("loc", ""),
                    row.get("file-name", "")
                ])
            )

            if name and (name in searchable or searchable in name):
                possible.append(row)

        if len(possible) == 1:
            candidate = possible[0]
            matched.append((audio, candidate))
            used_ids.add(str(candidate["id"]).strip())
        else:
            unmatched.append({
                "filename": audio.name,
                "possible_matches": "; ".join(
                    f'{r["id"]}: {r.get("en", "")} ({r.get("rec", "")})'
                    for r in possible
                ),
                "status": "ambiguous" if possible else "not found"
            })

    if matched:
        output_rows = []

        for audio, row in matched:
            item = dict(row)
            item["demo_audio_filename"] = audio.name
            item["demo_audio_path"] = str(audio.relative_to(AUDIO_DIR))
            output_rows.append(item)

        fields = list(output_rows[0].keys())

        with OUTPUT_CSV.open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(output_rows)

    if unmatched:
        with REPORT_CSV.open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=[
                    "filename", "possible_matches", "status"
                ]
            )
            writer.writeheader()
            writer.writerows(unmatched)

    print("Total audio files:", len(audio_files))
    print("Matched:", len(matched))
    print("Unmatched:", len(unmatched))
    print("Metadata CSV:", OUTPUT_CSV if matched else "Not created")
    print("Unmatched report:", REPORT_CSV if unmatched else "None")


if __name__ == "__main__":
    main()
