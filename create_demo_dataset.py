"""Build a balanced 50-recording demo_dataset covering all 28 Xeno-canto species."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "data" / "xeno_canto" / "audio"
METADATA_FILE = AUDIO_DIR / "metadata.csv"
DATABASE = ROOT / "database" / "wildsound.db"
BACKUPS_DIR = ROOT / "backups"

OUTPUT_DIR = ROOT / "demo_dataset"
OUTPUT_AUDIO = OUTPUT_DIR / "audio"
OUTPUT_CSV = OUTPUT_DIR / "metadata.csv"
SELECTION_REPORT_JSON = OUTPUT_DIR / "selection_report.json"

EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
TARGET_COUNT = 50


def normalize_xc_id(value: object) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    m = re.match(r"^(?:XC[-_ ]?)?(\d+)(?:\b|[-_ ])", text, re.I)
    return m.group(1) if m else None


def audio_is_valid(path: Path) -> tuple[bool, str]:
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                return False, "No audio stream found"
            for frame in container.decode(audio=0):
                if frame.samples > 0:
                    return True, ""
        return False, "No decoded audio frames"
    except Exception as exc:
        return False, str(exc)


def index_source_audio() -> tuple[dict[str, list[Path]], dict[str, Path], list[Path], list[Path]]:
    by_xc: dict[str, list[Path]] = defaultdict(list)
    by_name: dict[str, Path] = {}
    active_files: list[Path] = []
    invalid_dir_files: list[Path] = []

    for path in sorted(AUDIO_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if "invalid_audio" in path.parts:
            invalid_dir_files.append(path)
            continue
        active_files.append(path)
        by_name[path.name.lower()] = path
        xc = normalize_xc_id(path.name)
        if xc:
            by_xc[xc].append(path)

    return by_xc, by_name, active_files, invalid_dir_files


def fetch_birdnet_status(db_path: Path) -> tuple[dict[str, dict], set[str]]:
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    rows = db.execute(
        """
        SELECT
            r.id AS recording_id,
            r.recording_code,
            r.original_filename,
            sm.source_recording_id,
            MAX(CASE WHEN p.is_demo_prediction = 0 THEN p.confidence ELSE NULL END) AS best_confidence,
            COUNT(CASE WHEN p.is_demo_prediction = 0 THEN 1 END) AS birdnet_pred_count
        FROM recordings r
        LEFT JOIN source_metadata sm ON sm.recording_id = r.id
        LEFT JOIN predictions p ON p.recording_id = r.id
        WHERE r.is_demo = 0
        GROUP BY r.id
        """
    ).fetchall()
    db.close()

    by_xc: dict[str, dict] = {}
    in_db_no_birdnet: set[str] = set()
    for row in rows:
        xc = normalize_xc_id(row["source_recording_id"]) or normalize_xc_id(row["original_filename"])
        if not xc:
            continue
        if int(row["birdnet_pred_count"] or 0) > 0:
            by_xc[xc] = dict(row)
        else:
            in_db_no_birdnet.add(xc)

    return by_xc, in_db_no_birdnet


def backup_existing_demo_dataset() -> Path | None:
    if not OUTPUT_DIR.exists() or not any(OUTPUT_DIR.iterdir()):
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = BACKUPS_DIR / f"demo_dataset_{stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(OUTPUT_DIR, dest, dirs_exist_ok=True)
    return dest


def main(rebuild: bool = False) -> None:
    if not METADATA_FILE.exists():
        raise FileNotFoundError(METADATA_FILE)
    if not DATABASE.exists():
        raise FileNotFoundError(DATABASE)

    by_xc_files, by_name_files, active_files, invalid_dir_files = index_source_audio()
    birdnet_by_xc, in_db_no_birdnet = fetch_birdnet_status(DATABASE)

    with METADATA_FILE.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        meta_rows = list(reader)
        base_fieldnames = list(reader.fieldnames or [])

    if not base_fieldnames:
        raise RuntimeError("Metadata CSV has no header.")

    all_species: set[str] = set()
    groups: dict[str, list[tuple[tuple, dict, Path, dict]]] = defaultdict(list)
    seen_xc: set[str] = set()

    missing_or_invalid: list[dict[str, str]] = []
    without_birdnet: list[dict[str, str]] = []
    matched_meta_xc: set[str] = set()

    for p in invalid_dir_files:
        missing_or_invalid.append({
            "id": normalize_xc_id(p.name) or "",
            "filename": str(p.relative_to(AUDIO_DIR)),
            "reason": "Skipped inside invalid_audio directory",
        })

    for row in meta_rows:
        xc_id = normalize_xc_id(row.get("id"))
        sci_name = f"{row.get('gen', '').strip()} {row.get('sp', '').strip()}".strip()
        orig_fname = row.get("file-name", "").strip()
        if not xc_id or not sci_name:
            continue
        all_species.add(sci_name)
        if xc_id in seen_xc:
            continue
        seen_xc.add(xc_id)

        candidates = list(by_xc_files.get(xc_id, []))
        if orig_fname and orig_fname.lower() in by_name_files:
            p = by_name_files[orig_fname.lower()]
            if p not in candidates:
                candidates.append(p)

        if not candidates:
            in_invalid = any(normalize_xc_id(ip.name) == xc_id for ip in invalid_dir_files)
            if not in_invalid:
                missing_or_invalid.append({
                    "id": xc_id,
                    "filename": orig_fname,
                    "reason": "Audio file missing from data/xeno_canto/audio",
                })
            continue

        matched_meta_xc.add(xc_id)
        chosen_path = None
        last_err = ""
        for cand in candidates:
            ok, err = audio_is_valid(cand)
            if ok:
                chosen_path = cand
                break
            last_err = err

        if chosen_path is None:
            missing_or_invalid.append({
                "id": xc_id,
                "filename": candidates[0].name,
                "reason": f"Unreadable audio: {last_err}",
            })
            continue

        db_info = birdnet_by_xc.get(xc_id)
        if not db_info:
            reason = (
                "In SQLite without genuine BirdNET prediction (is_demo_prediction=0)"
                if xc_id in in_db_no_birdnet
                else "Not imported in SQLite database (no BirdNET predictions stored)"
            )
            without_birdnet.append({
                "id": xc_id,
                "scientific_name": sci_name,
                "common_name": row.get("en", "").strip(),
                "filename": chosen_path.name,
                "reason": reason,
            })
            continue

        quality = row.get("q", "").strip().upper()
        best_conf = float(db_info.get("best_confidence") or 0.0)
        sort_key = (0 if quality == "A" else 1, -best_conf, int(xc_id))
        groups[sci_name].append((sort_key, row, chosen_path, db_info))

    # Active audio files without metadata row
    meta_xc_set = {normalize_xc_id(r.get("id")) for r in meta_rows}
    meta_fn_set = {r.get("file-name", "").strip().lower() for r in meta_rows if r.get("file-name")}
    for p in active_files:
        pxc = normalize_xc_id(p.name)
        if (pxc and pxc in meta_xc_set) or p.name.lower() in meta_fn_set:
            continue
        missing_or_invalid.append({
            "id": pxc or "",
            "filename": str(p.relative_to(AUDIO_DIR)),
            "reason": "Audio file has no matching row in metadata.csv",
        })

    if len(groups) < len(all_species):
        missing_sp = sorted(all_species - set(groups.keys()))
        raise RuntimeError(
            f"Cannot cover all {len(all_species)} species. Missing eligible recordings for: {missing_sp}"
        )

    total_eligible = sum(len(v) for v in groups.values())
    if total_eligible < TARGET_COUNT:
        raise RuntimeError(
            f"Only {total_eligible} eligible recordings available across {len(groups)} species; need {TARGET_COUNT}."
        )

    for sci in groups:
        groups[sci].sort(key=lambda item: item[0])

    # Round-robin balanced selection: 1 per species first, then distribute remaining evenly
    species_sorted = sorted(groups.keys())
    cursors = {sci: 0 for sci in species_sorted}
    selected: list[tuple[str, dict, Path, dict]] = []

    while len(selected) < TARGET_COUNT:
        progressed = False
        # In subsequent rounds, prioritize species with more remaining eligible clips, then alphabetical
        order = (
            species_sorted
            if len(selected) < len(species_sorted)
            else sorted(species_sorted, key=lambda s: (- (len(groups[s]) - cursors[s]), s))
        )
        for sci in order:
            if len(selected) >= TARGET_COUNT:
                break
            idx = cursors[sci]
            if idx < len(groups[sci]):
                _, row, src_path, db_info = groups[sci][idx]
                selected.append((sci, row, src_path, db_info))
                cursors[sci] += 1
                progressed = True
        if not progressed:
            break

    if len(selected) != TARGET_COUNT or len({s[0] for s in selected}) != len(all_species):
        raise RuntimeError(
            f"Selection incomplete: {len(selected)} recordings, {len({s[0] for s in selected})} species."
        )

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        if not rebuild:
            raise RuntimeError(
                "demo_dataset already exists and is non-empty. Pass --rebuild (auto-backs up first)."
            )
        backup_path = backup_existing_demo_dataset()
        print("Backed up existing demo_dataset to:", backup_path)
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_AUDIO.mkdir(parents=True, exist_ok=True)

    output_rows: list[dict[str, str]] = []
    per_species_counts: dict[str, dict] = defaultdict(lambda: {"common_name": "", "count": 0, "ids": []})

    # Order output deterministically by scientific name, then XC ID
    selected.sort(key=lambda item: (item[0], int(normalize_xc_id(item[1].get("id")) or 0)))

    for sci, row, src_path, _db_info in selected:
        species_dir_name = sci.replace(" ", "_")
        rel_path = Path(species_dir_name) / src_path.name
        dest_path = OUTPUT_AUDIO / rel_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dest_path)

        clean_row = {k: row.get(k, "") for k in base_fieldnames}
        clean_row["demo_audio_filename"] = src_path.name
        clean_row["demo_audio_path"] = str(rel_path)
        output_rows.append(clean_row)

        xc_id = str(row.get("id", "")).strip()
        per_species_counts[sci]["common_name"] = row.get("en", "").strip()
        per_species_counts[sci]["count"] += 1
        per_species_counts[sci]["ids"].append(xc_id)

    out_fields = list(base_fieldnames)
    for col in ("demo_audio_filename", "demo_audio_path"):
        if col not in out_fields:
            out_fields.append(col)

    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(output_rows)

    report_data = {
        "total_selected": len(output_rows),
        "unique_species": len(per_species_counts),
        "selected_ids": [str(r["id"]).strip() for r in output_rows],
        "recordings_per_species": {sci: per_species_counts[sci] for sci in sorted(per_species_counts)},
        "missing_or_invalid_files": missing_or_invalid,
        "recordings_without_birdnet_predictions": without_birdnet,
    }
    with SELECTION_REPORT_JSON.open("w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    print("Created balanced demo_dataset:")
    print("  Total selected:", len(output_rows))
    print("  Unique species:", len(per_species_counts))
    print("  Selection report:", SELECTION_REPORT_JSON)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create balanced 50-recording WildSound AI demo dataset.")
    parser.add_argument("--rebuild", action="store_true", help="Back up existing demo_dataset and rebuild cleanly.")
    args = parser.parse_args()
    main(rebuild=args.rebuild)
