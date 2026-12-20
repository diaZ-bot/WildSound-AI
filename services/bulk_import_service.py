"""Bulk Xeno-canto dataset importer with dry-run, duplicate protection, backup, and resumable BirdNET inference."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import shutil
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from werkzeug.utils import secure_filename

from config import Config
from database.db import _apply_safe_migrations
from services.audio_service import allowed_file, extract_audio_metadata, get_extension
from services.classification_service import run_classification_for_recording

logger = logging.getLogger("wildsound.bulk_import")

XC_ID_REGEX = re.compile(r"XC(\d+)", re.IGNORECASE)

_IMPORT_LOCK = threading.Lock()
_ACTIVE_THREAD: threading.Thread | None = None
_STOP_REQUESTED = threading.Event()


def resolve_metadata_csv(audio_dir: Path, configured_csv: Path) -> Path:
    """Resolve metadata.csv location, checking configured path then audio_dir/metadata.csv."""
    if configured_csv.exists():
        return configured_csv
    fallback = audio_dir / "metadata.csv"
    if fallback.exists():
        return fallback
    return configured_csv


def _parse_float_or_none(val: Any) -> float | None:
    raw = str(val or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _parse_int_or_none(val: Any) -> int | None:
    raw = str(val or "").strip()
    if not raw:
        return None
    try:
        return int(float(raw))
    except ValueError:
        return None


def _clean_str_or_none(val: Any) -> str | None:
    raw = str(val or "").strip()
    return raw if raw else None


def read_xeno_canto_metadata(csv_path: Path) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """
    Load Xeno-canto metadata.csv.

    Returns:
        (by_xc_id, filename_to_xc_id)
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    by_id: dict[str, dict[str, str]] = {}
    by_filename: dict[str, str] = {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            xc_id = str(row.get("id") or "").strip()
            if not xc_id:
                continue
            by_id[xc_id] = row
            fname = str(row.get("file-name") or "").strip()
            if fname:
                by_filename[fname.lower()] = xc_id

    return by_id, by_filename


def backup_sqlite_database(db_path: Path, backup_dir: Path) -> Path:
    """Create a timestamped backup copy of the SQLite database before modifying it."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"wildsound_before_bulk_{ts}.db"
    src_conn = sqlite3.connect(str(db_path))
    dst_conn = sqlite3.connect(str(backup_path))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    logger.info("SQLite backup created at %s", backup_path)
    return backup_path


def _get_existing_xc_ids(conn: sqlite3.Connection) -> set[str]:
    """Return all Xeno-canto IDs already present in SQLite."""
    existing: set[str] = set()
    for row in conn.execute("SELECT source_recording_id FROM source_metadata").fetchall():
        if row["source_recording_id"]:
            existing.add(str(row["source_recording_id"]).strip())
    for row in conn.execute("SELECT recording_code FROM recordings WHERE recording_code LIKE 'XC-%'").fetchall():
        code = str(row["recording_code"] or "").strip()
        if code.startswith("XC-"):
            existing.add(code[3:])
    return existing


def _extract_xc_id(file_path: Path, filename_to_xc: dict[str, str]) -> str | None:
    """Extract XC ID from filename ('XC123456-...') or fallback to metadata file-name lookup."""
    match = XC_ID_REGEX.search(file_path.name)
    if match:
        return match.group(1)
    return filename_to_xc.get(file_path.name.lower())


def discover_xeno_canto_files(
    conn: sqlite3.Connection,
    audio_dir: Path,
    metadata_csv: Path,
    allowed_extensions: set[str],
    default_sr: int = 22050,
    verify_decode: bool = True,
) -> dict[str, Any]:
    """
    Scan audio_dir recursively, match files with metadata.csv, and classify into:
      ready_items, skipped_duplicates, missing_metadata, invalid_files.
    """
    if not audio_dir.exists():
        raise FileNotFoundError(f"Audio directory not found: {audio_dir}")

    resolved_csv = resolve_metadata_csv(audio_dir, metadata_csv)
    meta_by_id, filename_to_xc = read_xeno_canto_metadata(resolved_csv)
    existing_xc_ids = _get_existing_xc_ids(conn)

    all_files = sorted(
        (p for p in audio_dir.rglob("*") if p.is_file() and allowed_file(p.name, allowed_extensions)),
        key=lambda p: str(p).lower(),
    )

    ready_items: list[dict[str, Any]] = []
    skipped_duplicates: list[dict[str, Any]] = []
    missing_metadata: list[dict[str, Any]] = []
    skipped_invalid_audio: list[dict[str, Any]] = []
    invalid_files: list[dict[str, Any]] = []
    seen_xc_in_scan: set[str] = set()

    for path in all_files:
        rel_path = str(path.relative_to(audio_dir))
        parts_lower = {part.lower() for part in path.parts}

        # 1. Completely skip any files inside a directory named 'invalid_audio'
        if "invalid_audio" in parts_lower:
            entry = {
                "xc_id": _extract_xc_id(path, filename_to_xc),
                "filename": path.name,
                "path": str(path),
                "relative_path": rel_path,
                "reason": "Skipped: file is inside 'invalid_audio' directory.",
            }
            skipped_invalid_audio.append(entry)
            invalid_files.append(entry)
            continue

        xc_id = _extract_xc_id(path, filename_to_xc)

        if path.stat().st_size == 0:
            invalid_files.append(
                {
                    "xc_id": xc_id,
                    "filename": path.name,
                    "path": str(path),
                    "relative_path": rel_path,
                    "reason": "Audio file is empty (0 bytes).",
                }
            )
            continue

        # 2. Match against metadata.csv
        if not xc_id or xc_id not in meta_by_id:
            missing_metadata.append(
                {
                    "xc_id": xc_id,
                    "filename": path.name,
                    "path": str(path),
                    "relative_path": rel_path,
                    "reason": (
                        f"XC ID '{xc_id}' not found in metadata.csv."
                        if xc_id
                        else "No XC ID in filename and no matching file-name in metadata.csv."
                    ),
                }
            )
            continue

        # 3. Duplicate protection (existing DB or duplicate within folder scan)
        if xc_id in existing_xc_ids or xc_id in seen_xc_in_scan:
            reason = (
                f"XC-{xc_id} already exists in SQLite database."
                if xc_id in existing_xc_ids
                else f"Duplicate XC-{xc_id} encountered during directory scan."
            )
            skipped_duplicates.append(
                {
                    "xc_id": xc_id,
                    "filename": path.name,
                    "path": str(path),
                    "relative_path": rel_path,
                    "reason": reason,
                }
            )
            continue

        # 4. Audio decodability check (during dry-run or before import)
        if verify_decode:
            audio_meta = extract_audio_metadata(path, default_sr=default_sr)
            if not audio_meta.get("decodable", False) or float(audio_meta.get("duration_seconds") or 0.0) <= 0.0:
                invalid_files.append(
                    {
                        "xc_id": xc_id,
                        "filename": path.name,
                        "path": str(path),
                        "relative_path": rel_path,
                        "reason": audio_meta.get("decode_warning") or "Audio file has 0s duration or cannot be decoded.",
                    }
                )
                continue
        else:
            audio_meta = None

        seen_xc_in_scan.add(xc_id)
        ready_items.append(
            {
                "xc_id": xc_id,
                "filename": path.name,
                "path": str(path),
                "relative_path": rel_path,
                "metadata": meta_by_id[xc_id],
                "audio_meta": audio_meta,
            }
        )

    return {
        "audio_dir": str(audio_dir),
        "metadata_csv": str(resolved_csv),
        "total_audio_files": len(all_files),
        "metadata_records_found": len(meta_by_id),
        "matched_count": len(ready_items),
        "skipped_duplicates_count": len(skipped_duplicates),
        "missing_metadata_count": len(missing_metadata),
        "skipped_invalid_audio_count": len(skipped_invalid_audio),
        "invalid_files_count": len(invalid_files),
        "ready_items": ready_items,
        "skipped_duplicates": skipped_duplicates,
        "missing_metadata": missing_metadata,
        "skipped_invalid_audio": skipped_invalid_audio,
        "invalid_files": invalid_files,
    }


def _open_conn(db_path: Path, schema_path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if schema_path and schema_path.exists():
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        _apply_safe_migrations(conn)
    return conn


def _build_recording_fields(
    xc_id: str,
    src_path: Path,
    stored_filename: str,
    audio_meta: dict[str, Any],
    meta: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map Xeno-canto metadata row into `recordings` and `source_metadata` values without inventing data."""
    gen = _clean_str_or_none(meta.get("gen"))
    sp = _clean_str_or_none(meta.get("sp"))
    ssp = _clean_str_or_none(meta.get("ssp"))
    scientific_name = " ".join(p for p in (gen, sp) if p) or None
    common_name = _clean_str_or_none(meta.get("en"))
    recordist = _clean_str_or_none(meta.get("rec"))
    country = _clean_str_or_none(meta.get("cnt"))
    loc = _clean_str_or_none(meta.get("loc"))
    lat = _parse_float_or_none(meta.get("lat"))
    lon = _parse_float_or_none(meta.get("lon"))
    alt = _clean_str_or_none(meta.get("alt"))
    rec_date = _clean_str_or_none(meta.get("date"))
    rec_time = _clean_str_or_none(meta.get("time"))
    rec_type = _clean_str_or_none(meta.get("type"))
    sex = _clean_str_or_none(meta.get("sex"))
    stage = _clean_str_or_none(meta.get("stage"))
    method = _clean_str_or_none(meta.get("method"))
    dvc = _clean_str_or_none(meta.get("dvc"))
    mic = _clean_str_or_none(meta.get("mic"))
    smp = _parse_int_or_none(meta.get("smp"))
    length_txt = _clean_str_or_none(meta.get("length"))
    quality = _clean_str_or_none(meta.get("q"))
    page_url = _clean_str_or_none(meta.get("url"))
    download_url = _clean_str_or_none(meta.get("file"))
    licence_url = _clean_str_or_none(meta.get("lic"))
    orig_fname = _clean_str_or_none(meta.get("file-name")) or src_path.name
    remarks = _clean_str_or_none(meta.get("rmk"))

    # Recording table fields (preserve NOT NULL constraints honestly using 'Unknown' only if absent)
    display_location = ", ".join(p for p in (loc, country) if p) or "Unknown"
    display_date = rec_date or "Unknown"
    display_title = f"{common_name or scientific_name or src_path.stem} (XC{xc_id})"
    device_parts = [p for p in (dvc, mic) if p]
    device_info = " | ".join(device_parts)

    note_parts = [f"Xeno-canto ID: XC{xc_id}"]
    if scientific_name:
        note_parts.append(f"Source taxon: {scientific_name}")
    if recordist:
        note_parts.append(f"Recordist: {recordist}")
    if quality:
        note_parts.append(f"Quality: {quality}")
    if licence_url:
        note_parts.append(f"Licence: {licence_url}")
    if page_url:
        note_parts.append(f"Source URL: {page_url}")

    recording_data = {
        "recording_code": f"XC-{xc_id}",
        "title": display_title,
        "filename": stored_filename,
        "original_filename": orig_fname,
        "file_format": get_extension(src_path.name),
        "file_size_bytes": audio_meta["file_size_bytes"],
        "duration_seconds": audio_meta["duration_seconds"],
        "sample_rate": audio_meta["sample_rate"],
        "channels": audio_meta["channels"],
        "location": display_location,
        "latitude": lat,
        "longitude": lon,
        "recorded_date": display_date,
        "habitat": "",
        "device_info": device_info,
        "notes": " | ".join(note_parts),
    }

    source_data = {
        "source_provider": "xeno-canto",
        "source_recording_id": xc_id,
        "scientific_name": scientific_name,
        "common_name": common_name,
        "genus": gen,
        "species_epithet": sp,
        "subspecies": ssp,
        "recordist": recordist,
        "country": country,
        "location": loc,
        "latitude": lat,
        "longitude": lon,
        "altitude": alt,
        "recorded_date": rec_date,
        "recorded_time": rec_time,
        "recording_type": rec_type,
        "sex": sex,
        "life_stage": stage,
        "recording_method": method,
        "equipment": dvc,
        "microphone": mic,
        "sample_rate_hz": smp,
        "duration_text": length_txt,
        "quality": quality,
        "page_url": page_url,
        "download_url": download_url,
        "licence_url": licence_url,
        "original_filename": orig_fname,
        "remarks": remarks,
        "raw_metadata_json": json.dumps(meta, ensure_ascii=False),
    }
    return recording_data, source_data


def _record_item(
    conn: sqlite3.Connection,
    run_id: int,
    xc_id: str | None,
    file_path: str,
    filename: str,
    status: str,
    recording_id: int | None = None,
    birdnet_completed: int = 0,
    error_reason: str = "",
) -> None:
    conn.execute(
        """
        INSERT INTO bulk_import_items (
            run_id, xc_id, file_path, filename, status,
            recording_id, birdnet_completed, error_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (run_id, xc_id, file_path, filename, status, recording_id, birdnet_completed, error_reason),
    )


def run_bulk_import(
    db_path: Path,
    schema_path: Path,
    upload_dir: Path,
    birdnet_output_dir: Path,
    audio_dir: Path,
    metadata_csv: Path,
    backup_dir: Path,
    allowed_extensions: set[str],
    default_sr: int = 22050,
    min_confidence: float = 0.1,
    top_k: int = 5,
    dry_run: bool = False,
    limit: int | None = None,
    resume_run_id: int | None = None,
) -> dict[str, Any]:
    """
    Execute a dry-run or full/limited sequential Xeno-canto bulk import with BirdNET v3.0.
    """
    _STOP_REQUESTED.clear()
    upload_dir.mkdir(parents=True, exist_ok=True)
    birdnet_output_dir.mkdir(parents=True, exist_ok=True)

    conn = _open_conn(db_path, schema_path)
    try:
        discovery = discover_xeno_canto_files(
            conn,
            audio_dir=audio_dir,
            metadata_csv=metadata_csv,
            allowed_extensions=allowed_extensions,
            default_sr=default_sr,
            verify_decode=False,
        )

        backup_path_str = ""
        if not dry_run:
            backup_path = backup_sqlite_database(db_path, backup_dir)
            backup_path_str = str(backup_path)

        ready_items = discovery["ready_items"]
        if limit is not None and limit > 0:
            ready_items = ready_items[:limit]

        mode = "dry_run" if dry_run else "import"
        cur = conn.execute(
            """
            INSERT INTO bulk_import_runs (
                mode, status, audio_dir, metadata_csv, limit_count, backup_path,
                total_audio_files, metadata_records_found, matched_count,
                skipped_duplicates_count, missing_metadata_count, invalid_files_count,
                current_index, current_filename
            ) VALUES (?, 'running', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '')
            """,
            (
                mode,
                str(audio_dir),
                discovery["metadata_csv"],
                limit,
                backup_path_str,
                discovery["total_audio_files"],
                discovery["metadata_records_found"],
                len(ready_items),
                discovery["skipped_duplicates_count"],
                discovery["missing_metadata_count"],
                discovery["invalid_files_count"],
            ),
        )
        run_id = int(cur.lastrowid)

        for item in discovery["skipped_duplicates"]:
            _record_item(conn, run_id, item["xc_id"], item["path"], item["filename"], "skipped_duplicate", error_reason=item["reason"])
        for item in discovery["missing_metadata"]:
            _record_item(conn, run_id, item["xc_id"], item["path"], item["filename"], "missing_metadata", error_reason=item["reason"])
        for item in discovery["invalid_files"]:
            _record_item(conn, run_id, item["xc_id"], item["path"], item["filename"], "invalid_audio", error_reason=item["reason"])

        if dry_run:
            for item in ready_items:
                _record_item(conn, run_id, item["xc_id"], item["path"], item["filename"], "dry_run_ready")
            ready_list = [
                {
                    "xc_id": i["xc_id"],
                    "filename": i["filename"],
                    "relative_path": i["relative_path"],
                    "scientific_name": f"{i['metadata'].get('gen', '')} {i['metadata'].get('sp', '')}".strip(),
                    "common_name": i["metadata"].get("en", ""),
                }
                for i in ready_items
            ]
            report = {
                "run_id": run_id,
                "mode": "dry_run",
                "status": "completed",
                "birdnet_executed": False,
                "audio_dir": discovery["audio_dir"],
                "metadata_csv": discovery["metadata_csv"],
                "total_audio_files_found": discovery["total_audio_files"],
                "total_audio_files": discovery["total_audio_files"],
                "metadata_records_found": discovery["metadata_records_found"],
                "skipped_invalid_audio_count": discovery["skipped_invalid_audio_count"],
                "files_ready_for_import_count": len(ready_list),
                "matched_count": discovery["matched_count"],
                "planned_count": len(ready_items),
                "skipped_duplicates_count": discovery["skipped_duplicates_count"],
                "missing_metadata_count": discovery["missing_metadata_count"],
                "invalid_files_count": discovery["invalid_files_count"],
                "skipped_invalid_audio": discovery["skipped_invalid_audio"],
                "files_ready_for_import": ready_list,
                "skipped_duplicates": discovery["skipped_duplicates"],
                "missing_metadata": discovery["missing_metadata"],
                "invalid_files": discovery["invalid_files"],
            }
            conn.execute(
                """
                UPDATE bulk_import_runs
                SET status = 'completed', report_json = ?, finished_at = datetime('now')
                WHERE id = ?
                """,
                (json.dumps(report), run_id),
            )
            conn.commit()
            return report

        conn.commit()

        imported_count = 0
        birdnet_completed_count = 0
        failed_count = 0
        failed_details: list[dict[str, Any]] = []
        imported_details: list[dict[str, Any]] = []

        for idx, item in enumerate(ready_items, start=1):
            if _STOP_REQUESTED.is_set():
                conn.execute(
                    "UPDATE bulk_import_runs SET status = 'stopped', finished_at = datetime('now') WHERE id = ?",
                    (run_id,),
                )
                conn.commit()
                break

            xc_id = item["xc_id"]
            src_path = Path(item["path"])
            conn.execute(
                "UPDATE bulk_import_runs SET current_index = ?, current_filename = ? WHERE id = ?",
                (idx, src_path.name, run_id),
            )
            conn.commit()

            safe_name = secure_filename(src_path.name) or f"XC{xc_id}.{get_extension(src_path.name)}"
            stored_filename = f"xc_{xc_id}_{safe_name}"
            dest_path = upload_dir / stored_filename
            if dest_path.exists():
                stored_filename = f"xc_{xc_id}_{run_id}_{safe_name}"
                dest_path = upload_dir / stored_filename

            try:
                audio_meta = item["audio_meta"] or extract_audio_metadata(src_path, default_sr=default_sr)
                if not audio_meta.get("decodable", False):
                    raise RuntimeError(audio_meta.get("decode_warning") or "Audio file could not be decoded.")

                shutil.copy2(str(src_path), str(dest_path))

                rec_data, src_data = _build_recording_fields(
                    xc_id=xc_id,
                    src_path=src_path,
                    stored_filename=stored_filename,
                    audio_meta=audio_meta,
                    meta=item["metadata"],
                )

                cur_rec = conn.execute(
                    """
                    INSERT INTO recordings (
                        recording_code, title, filename, original_filename, file_format,
                        file_size_bytes, duration_seconds, sample_rate, channels,
                        location, latitude, longitude, recorded_date, habitat,
                        device_info, notes, validation_status, is_demo
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0)
                    """,
                    (
                        rec_data["recording_code"],
                        rec_data["title"],
                        rec_data["filename"],
                        rec_data["original_filename"],
                        rec_data["file_format"],
                        rec_data["file_size_bytes"],
                        rec_data["duration_seconds"],
                        rec_data["sample_rate"],
                        rec_data["channels"],
                        rec_data["location"],
                        rec_data["latitude"],
                        rec_data["longitude"],
                        rec_data["recorded_date"],
                        rec_data["habitat"],
                        rec_data["device_info"],
                        rec_data["notes"],
                    ),
                )
                recording_id = int(cur_rec.lastrowid)

                conn.execute(
                    """
                    INSERT INTO source_metadata (
                        recording_id, source_provider, source_recording_id,
                        scientific_name, common_name, genus, species_epithet, subspecies,
                        recordist, country, location, latitude, longitude, altitude,
                        recorded_date, recorded_time, recording_type, sex, life_stage,
                        recording_method, equipment, microphone, sample_rate_hz,
                        duration_text, quality, page_url, download_url, licence_url,
                        original_filename, remarks, raw_metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        recording_id,
                        src_data["source_provider"],
                        src_data["source_recording_id"],
                        src_data["scientific_name"],
                        src_data["common_name"],
                        src_data["genus"],
                        src_data["species_epithet"],
                        src_data["subspecies"],
                        src_data["recordist"],
                        src_data["country"],
                        src_data["location"],
                        src_data["latitude"],
                        src_data["longitude"],
                        src_data["altitude"],
                        src_data["recorded_date"],
                        src_data["recorded_time"],
                        src_data["recording_type"],
                        src_data["sex"],
                        src_data["life_stage"],
                        src_data["recording_method"],
                        src_data["equipment"],
                        src_data["microphone"],
                        src_data["sample_rate_hz"],
                        src_data["duration_text"],
                        src_data["quality"],
                        src_data["page_url"],
                        src_data["download_url"],
                        src_data["licence_url"],
                        src_data["original_filename"],
                        src_data["remarks"],
                        src_data["raw_metadata_json"],
                    ),
                )

                csv_out_path = birdnet_output_dir / f"{rec_data['recording_code']}_{dest_path.stem}_birdnet.csv"
                bn_result = run_classification_for_recording(
                    conn,
                    recording_id=recording_id,
                    audio_path=dest_path,
                    backend="birdnet",
                    csv_out_path=csv_out_path,
                    min_confidence=min_confidence,
                    top_k=top_k,
                )
                conn.commit()

                imported_count += 1
                birdnet_completed_count += 1
                _record_item(
                    conn,
                    run_id,
                    xc_id,
                    str(src_path),
                    src_path.name,
                    "imported",
                    recording_id=recording_id,
                    birdnet_completed=1,
                )
                top_pred = bn_result["predictions"][0] if bn_result["predictions"] else None
                imported_details.append(
                    {
                        "recording_id": recording_id,
                        "recording_code": rec_data["recording_code"],
                        "xc_id": xc_id,
                        "filename": src_path.name,
                        "source_species": src_data["common_name"] or src_data["scientific_name"],
                        "birdnet_top_species": top_pred["common_name"] if top_pred else "No detections above threshold",
                        "birdnet_confidence": top_pred["confidence"] if top_pred else 0.0,
                        "csv_path": bn_result.get("csv_path"),
                    }
                )
                logger.info(
                    "[%d/%d] Imported XC-%s (%s) -> BirdNET: %s",
                    idx,
                    len(ready_items),
                    xc_id,
                    src_path.name,
                    top_pred["common_name"] if top_pred else "none",
                )
            except Exception as exc:
                conn.rollback()
                if dest_path.exists():
                    dest_path.unlink(missing_ok=True)
                failed_count += 1
                err_text = str(exc)
                failed_details.append(
                    {
                        "xc_id": xc_id,
                        "filename": src_path.name,
                        "path": str(src_path),
                        "reason": err_text,
                    }
                )
                _record_item(
                    conn,
                    run_id,
                    xc_id,
                    str(src_path),
                    src_path.name,
                    "failed",
                    error_reason=err_text,
                )
                logger.error("[%d/%d] Failed XC-%s (%s): %s", idx, len(ready_items), xc_id, src_path.name, err_text)

            conn.execute(
                """
                UPDATE bulk_import_runs
                SET imported_count = ?, birdnet_completed_count = ?, failed_count = ?
                WHERE id = ?
                """,
                (imported_count, birdnet_completed_count, failed_count, run_id),
            )
            conn.commit()

        final_status = "stopped" if _STOP_REQUESTED.is_set() else "completed"
        report = {
            "run_id": run_id,
            "mode": "import",
            "status": final_status,
            "backup_path": backup_path_str,
            "audio_dir": discovery["audio_dir"],
            "metadata_csv": discovery["metadata_csv"],
            "total_audio_files": discovery["total_audio_files"],
            "metadata_records_found": discovery["metadata_records_found"],
            "matched_count": discovery["matched_count"],
            "attempted_count": len(ready_items),
            "imported_count": imported_count,
            "birdnet_completed_count": birdnet_completed_count,
            "failed_count": failed_count,
            "skipped_duplicates_count": discovery["skipped_duplicates_count"],
            "missing_metadata_count": discovery["missing_metadata_count"],
            "invalid_files_count": discovery["invalid_files_count"],
            "failed_recordings": failed_details,
            "skipped_duplicates": discovery["skipped_duplicates"],
            "missing_metadata": discovery["missing_metadata"],
            "invalid_files": discovery["invalid_files"],
            "imported_recordings": imported_details,
        }

        report_file = backup_dir / f"bulk_import_report_run_{run_id}.json"
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

        conn.execute(
            """
            UPDATE bulk_import_runs
            SET status = ?, report_json = ?, finished_at = datetime('now')
            WHERE id = ?
            """,
            (final_status, json.dumps(report), run_id),
        )
        conn.commit()
        return report
    finally:
        conn.close()


def start_background_import(app_config: dict[str, Any], limit: int | None = None, dry_run: bool = False) -> dict[str, Any]:
    """Launch sequential bulk import in a background thread so the Flask dashboard stays responsive."""
    global _ACTIVE_THREAD
    with _IMPORT_LOCK:
        if _ACTIVE_THREAD is not None and _ACTIVE_THREAD.is_alive():
            raise RuntimeError("A bulk import job is already running.")

        def _worker() -> None:
            try:
                run_bulk_import(
                    db_path=Path(app_config["DATABASE_PATH"]),
                    schema_path=Path(app_config["SCHEMA_PATH"]),
                    upload_dir=Path(app_config["UPLOAD_FOLDER"]),
                    birdnet_output_dir=Path(app_config["BIRDNET_OUTPUT_FOLDER"]),
                    audio_dir=Path(app_config["XENO_CANTO_AUDIO_DIR"]),
                    metadata_csv=Path(app_config["XENO_CANTO_METADATA_CSV"]),
                    backup_dir=Path(app_config["DATABASE_BACKUP_DIR"]),
                    allowed_extensions=set(app_config["ALLOWED_EXTENSIONS"]),
                    default_sr=int(app_config["DEFAULT_SAMPLE_RATE"]),
                    min_confidence=float(app_config["BIRDNET_MIN_CONFIDENCE"]),
                    top_k=int(app_config["BIRDNET_TOP_K"]),
                    dry_run=dry_run,
                    limit=limit,
                )
            except Exception:
                logger.exception("Background bulk import crashed.")

        _ACTIVE_THREAD = threading.Thread(target=_worker, daemon=True)
        _ACTIVE_THREAD.start()
        return {"started": True, "mode": "dry_run" if dry_run else "import", "limit": limit}


def stop_background_import() -> bool:
    """Signal an active background bulk import to stop safely after the current recording."""
    if _ACTIVE_THREAD is not None and _ACTIVE_THREAD.is_alive():
        _STOP_REQUESTED.set()
        return True
    return False


def get_bulk_import_status(conn: sqlite3.Connection) -> dict[str, Any]:
    """Return latest run progress, failed/invalid/missing lists, and overall DB Xeno-canto stats."""
    is_running = _ACTIVE_THREAD is not None and _ACTIVE_THREAD.is_alive()

    latest_run = conn.execute(
        "SELECT * FROM bulk_import_runs ORDER BY id DESC LIMIT 1"
    ).fetchone()

    total_xc_imported = int(
        conn.execute("SELECT COUNT(*) FROM source_metadata WHERE source_provider = 'xeno-canto'").fetchone()[0]
    )
    total_xc_with_birdnet = int(
        conn.execute(
            """
            SELECT COUNT(DISTINCT sm.recording_id)
            FROM source_metadata sm
            JOIN predictions p ON p.recording_id = sm.recording_id
            WHERE p.is_demo_prediction = 0
            """
        ).fetchone()[0]
    )

    run_dict = dict(latest_run) if latest_run else None
    if run_dict and not is_running and run_dict["status"] == "running":
        run_dict["status"] = "interrupted"
    failed_items: list[dict[str, Any]] = []
    skipped_items: list[dict[str, Any]] = []
    missing_items: list[dict[str, Any]] = []
    invalid_items: list[dict[str, Any]] = []

    if run_dict:
        items = conn.execute(
            """
            SELECT xc_id, filename, file_path, status, error_reason, processed_at
            FROM bulk_import_items
            WHERE run_id = ? AND status IN ('failed', 'skipped_duplicate', 'missing_metadata', 'invalid_audio')
            ORDER BY id ASC
            """,
            (run_dict["id"],),
        ).fetchall()
        for it in items:
            d = dict(it)
            if d["status"] == "failed":
                failed_items.append(d)
            elif d["status"] == "skipped_duplicate":
                skipped_items.append(d)
            elif d["status"] == "missing_metadata":
                missing_items.append(d)
            elif d["status"] == "invalid_audio":
                invalid_items.append(d)

    return {
        "is_running": is_running,
        "total_xc_imported": total_xc_imported,
        "total_xc_with_birdnet": total_xc_with_birdnet,
        "latest_run": run_dict,
        "failed_items": failed_items,
        "skipped_items": skipped_items,
        "missing_items": missing_items,
        "invalid_items": invalid_items,
    }


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="WildSound AI Xeno-canto Bulk Importer")
    parser.add_argument("--dry-run", action="store_true", help="Inspect files and metadata without modifying DB")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of recordings to import (e.g. 3)")
    parser.add_argument("--audio-dir", type=Path, default=Config.XENO_CANTO_AUDIO_DIR)
    parser.add_argument("--metadata-csv", type=Path, default=Config.XENO_CANTO_METADATA_CSV)
    args = parser.parse_args()

    report = run_bulk_import(
        db_path=Config.DATABASE_PATH,
        schema_path=Config.SCHEMA_PATH,
        upload_dir=Config.UPLOAD_FOLDER,
        birdnet_output_dir=Config.BIRDNET_OUTPUT_FOLDER,
        audio_dir=args.audio_dir,
        metadata_csv=args.metadata_csv,
        backup_dir=Config.DATABASE_BACKUP_DIR,
        allowed_extensions=Config.ALLOWED_EXTENSIONS,
        default_sr=Config.DEFAULT_SAMPLE_RATE,
        min_confidence=Config.BIRDNET_MIN_CONFIDENCE,
        top_k=Config.BIRDNET_TOP_K,
        dry_run=args.dry_run,
        limit=args.limit,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
