"""Verify WildSound AI 50-recording, 28-species balanced demo_dataset."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import Counter
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parent

SOURCE_AUDIO_DIR = ROOT / "data" / "xeno_canto" / "audio"
SOURCE_META_CSV = SOURCE_AUDIO_DIR / "metadata.csv"
DATABASE = ROOT / "database" / "wildsound.db"

AUDIO_DIR = ROOT / "demo_dataset" / "audio"
METADATA_CSV = ROOT / "demo_dataset" / "metadata.csv"
REPORT_CSV = ROOT / "demo_dataset" / "verification_report.csv"

EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
EXPECTED_RECORDINGS = 50
EXPECTED_SPECIES = 28


def normalize_xc_id(value: object) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    m = re.match(r"^(?:XC[-_ ]?)?(\d+)(?:\b|[-_ ])", text, re.I)
    return m.group(1) if m else None


def main() -> int:
    if not AUDIO_DIR.exists():
        raise FileNotFoundError(AUDIO_DIR)
    if not METADATA_CSV.exists():
        raise FileNotFoundError(METADATA_CSV)
    if not DATABASE.exists():
        raise FileNotFoundError(DATABASE)

    with METADATA_CSV.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    expected_species_set: set[str] = set()
    if SOURCE_META_CSV.exists():
        with SOURCE_META_CSV.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                sci = f"{r.get('gen', '').strip()} {r.get('sp', '').strip()}".strip()
                if sci:
                    expected_species_set.add(sci)

    audio_files = [
        p for p in AUDIO_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    # Query SQLite for genuine BirdNET predictions
    db = sqlite3.connect(DATABASE)
    db.row_factory = sqlite3.Row
    db_rows = db.execute(
        """
        SELECT
            sm.source_recording_id,
            r.original_filename,
            COUNT(CASE WHEN p.is_demo_prediction = 0 THEN 1 END) AS birdnet_preds
        FROM recordings r
        LEFT JOIN source_metadata sm ON sm.recording_id = r.id
        LEFT JOIN predictions p ON p.recording_id = r.id
        WHERE r.is_demo = 0
        GROUP BY r.id
        """
    ).fetchall()
    db.close()

    birdnet_xc_ids: set[str] = set()
    for dbr in db_rows:
        if int(dbr["birdnet_preds"] or 0) > 0:
            xc = normalize_xc_id(dbr["source_recording_id"]) or normalize_xc_id(dbr["original_filename"])
            if xc:
                birdnet_xc_ids.add(xc)

    ids = [r.get("id", "").strip() for r in rows]
    unique_ids = bool(ids) and len(set(ids)) == len(ids) and all(bool(i) for i in ids)

    species_counts: Counter[str] = Counter()
    species_common: dict[str, str] = {}
    format_counts: Counter[str] = Counter()
    results: list[dict[str, str]] = []

    for row in rows:
        xc_id = row.get("id", "").strip()
        sci_name = f"{row.get('gen', '').strip()} {row.get('sp', '').strip()}".strip()
        common_name = row.get("en", "").strip()
        relative_path = row.get("demo_audio_path", "").strip()
        audio_path = AUDIO_DIR / relative_path

        species_counts[sci_name] += 1
        species_common[sci_name] = common_name

        status = "PASS"
        error = ""

        if not relative_path or not audio_path.is_file():
            status = "FAIL"
            error = "Audio file not found"
        else:
            format_counts[audio_path.suffix.lstrip(".").upper()] += 1
            try:
                decoded_frames = 0
                with av.open(str(audio_path)) as container:
                    if not container.streams.audio:
                        raise ValueError("No audio stream found")
                    for frame in container.decode(audio=0):
                        if frame.samples > 0:
                            decoded_frames += 1
                if decoded_frames == 0:
                    raise ValueError("No audio frames decoded")
            except Exception as exc:
                status = "FAIL"
                error = f"Audio decode failed: {exc}"

        if status == "PASS" and (normalize_xc_id(xc_id) or "") not in birdnet_xc_ids:
            status = "FAIL"
            error = "Missing genuine BirdNET prediction (is_demo_prediction=0) in SQLite"

        results.append(
            {
                "id": xc_id,
                "common_name": common_name,
                "scientific_name": sci_name,
                "audio_filename": row.get("demo_audio_filename", ""),
                "status": status,
                "error": error,
            }
        )

    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = len(results) - passed
    covered_species = set(species_counts.keys())
    all_expected_covered = (
        covered_species == expected_species_set
        if expected_species_set
        else len(covered_species) == EXPECTED_SPECIES
    )
    min_per_sp = min(species_counts.values()) if species_counts else 0
    max_per_sp = max(species_counts.values()) if species_counts else 0

    with REPORT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "common_name", "scientific_name", "audio_filename", "status", "error"],
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n========== DEMO DATASET VERIFICATION ==========")
    print("Audio files found:", len(audio_files))
    print("Metadata rows:", len(rows))
    print("Unique recording IDs:", unique_ids)
    print("Unique species covered:", len(covered_species))
    print("All source species covered:", all_expected_covered)
    print(f"Per-species balance (min..max): {min_per_sp}..{max_per_sp}")
    print("Audio formats:", dict(sorted(format_counts.items())))
    print("Readable & BirdNET-backed recordings:", passed)
    print("Failed / invalid:", failed)

    print("\nRecordings per species:")
    for sci in sorted(species_counts):
        print(f"  {sci:30s} ({species_common.get(sci, '')}): {species_counts[sci]}")

    print("\nSelected recording IDs:", ", ".join(ids))

    if failed:
        print("\nFAILED RECORDINGS:")
        for r in results:
            if r["status"] == "FAIL":
                print(f"  {r['id']} {r['audio_filename']} -> {r['error']}")

    print("\nReport saved to:", REPORT_CSV)

    all_ok = (
        len(audio_files) == EXPECTED_RECORDINGS
        and len(rows) == EXPECTED_RECORDINGS
        and unique_ids
        and len(covered_species) == EXPECTED_SPECIES
        and all_expected_covered
        and passed == EXPECTED_RECORDINGS
    )
    print("\nRESULT:", "ALL CHECKS PASSED" if all_ok else "CHECKS NEED ATTENTION")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
