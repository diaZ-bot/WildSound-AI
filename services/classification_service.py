"""Species classification service with real BirdNET v3.0 integration and demo fallback."""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from services.audio_service import analyze_audio_file

logger = logging.getLogger("wildsound.classification")


def _parse_birdnet_timestamp(ts_str: str) -> float:
    """Parse BirdNET CSV timestamp ('HH:MM:SS.ss' or float seconds) into seconds."""
    raw = (ts_str or "").strip().strip('"')
    if not raw:
        return 0.0
    if ":" not in raw:
        return float(raw)
    parts = raw.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return round(int(h) * 3600 + int(m) * 60 + float(s), 2)
    if len(parts) == 2:
        m, s = parts
        return round(int(m) * 60 + float(s), 2)
    return float(raw)


def _format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.s for UI display."""
    s = max(0.0, float(seconds))
    mins = int(s // 60)
    rem = s - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def _split_birdnet_species_label(raw_label: str) -> tuple[str, str]:
    """
    Parse BirdNET species label ('Scientific name_Common name' or 'Scientific name Common name')
    into (common_name, scientific_name).
    """
    cleaned = (raw_label or "").strip().strip('"')
    if "_" in cleaned:
        sci, common = cleaned.split("_", 1)
        return common.strip() or sci.strip(), sci.strip()
    return cleaned, cleaned


@dataclass
class PredictionCandidate:
    """Single predicted species candidate or detection segment."""

    common_name: str
    scientific_name: str
    confidence: float
    rank: int
    start_time_sec: float
    end_time_sec: float
    rationale: str
    start_timestamp: str = ""
    end_timestamp: str = ""
    extra_segments: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.start_timestamp:
            self.start_timestamp = _format_timestamp(self.start_time_sec)
        if not self.end_timestamp:
            self.end_timestamp = _format_timestamp(self.end_time_sec)


class SpeciesClassifierAdapter(ABC):
    """Abstract adapter interface for bioacoustic species classifiers."""

    model_name: str = "AbstractClassifier"
    model_version: str = "0.0"
    is_demo: bool = True

    @abstractmethod
    def predict(
        self,
        audio_path: Path,
        duration_seconds: float,
        species_catalog: list[str],
        latitude: float | None = None,
        longitude: float | None = None,
        csv_out_path: Path | None = None,
    ) -> list[PredictionCandidate]:
        """Return ranked species predictions for an acoustic recording."""


class BirdNETAdapter(SpeciesClassifierAdapter):
    """
    Official BirdNET v3.0 Analyzer integration via isolated worker subprocess.

    Executes `services.birdnet_worker` to generate the BirdNET CSV output file,
    verifies the CSV output on disk, parses species + confidence + timestamps,
    and returns structured PredictionCandidate objects (`is_demo = False`).
    """

    model_name = "BirdNET-Analyzer"
    model_version = "3.0 (PyTorch)"
    is_demo = False

    def __init__(self, min_confidence: float = 0.1, top_k: int = 5) -> None:
        self.min_confidence = min_confidence
        self.top_k = top_k
        self.last_csv_path: Path | None = None
        self.last_raw_detections: list[dict[str, Any]] = []

    def is_available(self) -> bool:
        try:
            import birdnet  # noqa: F401
            return True
        except ImportError:
            return False

    def predict(
        self,
        audio_path: Path,
        duration_seconds: float,
        species_catalog: list[str],
        latitude: float | None = None,
        longitude: float | None = None,
        csv_out_path: Path | None = None,
    ) -> list[PredictionCandidate]:
        if not self.is_available():
            raise RuntimeError(
                "BirdNET package (`birdnet`) is not installed in the active Python environment."
            )

        if csv_out_path is None:
            csv_out_path = audio_path.parent / "birdnet_outputs" / f"{audio_path.stem}_birdnet.csv"
        csv_out_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_csv_path = csv_out_path
        self.last_raw_detections = []

        project_root = Path(__file__).resolve().parent.parent
        cmd = [
            sys.executable,
            "-m",
            "services.birdnet_worker",
            "--audio",
            str(audio_path),
            "--csv-out",
            str(csv_out_path),
            "--min-conf",
            str(self.min_confidence),
            "--top-k",
            str(self.top_k),
        ]

        logger.info("BirdNET analysis started for %s (csv target: %s)", audio_path.name, csv_out_path)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(project_root) + os.pathsep + env.get("PYTHONPATH", "")

        proc = subprocess.run(
            cmd,
            cwd=str(project_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )

        if proc.returncode != 0:
            err_msg = proc.stderr.strip() or proc.stdout.strip() or f"Exit code {proc.returncode}"
            try:
                err_json = json.loads(err_msg.splitlines()[-1])
                err_msg = err_json.get("error", err_msg)
            except Exception:
                pass
            logger.error("BirdNET analysis failed for %s: %s", audio_path.name, err_msg)
            raise RuntimeError(f"BirdNET analysis failed: {err_msg}")

        logger.info("BirdNET analysis completed for %s", audio_path.name)

        if not csv_out_path.exists():
            raise RuntimeError(f"BirdNET finished without producing CSV output at {csv_out_path}")

        detections: list[dict[str, Any]] = []
        with csv_out_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                raw_species = (row.get("species_name") or "").strip()
                if not raw_species:
                    continue
                common_name, scientific_name = _split_birdnet_species_label(raw_species)
                start_sec = _parse_birdnet_timestamp(row.get("start_time", "0"))
                end_sec = _parse_birdnet_timestamp(row.get("end_time", "0"))
                conf = float(row.get("confidence", 0.0))
                detections.append(
                    {
                        "raw_species_name": raw_species,
                        "common_name": common_name,
                        "scientific_name": scientific_name,
                        "confidence": round(conf, 4),
                        "start_time_sec": start_sec,
                        "end_time_sec": end_sec,
                        "start_timestamp": _format_timestamp(start_sec),
                        "end_timestamp": _format_timestamp(end_sec),
                    }
                )

        self.last_raw_detections = detections
        logger.info(
            "CSV output found and parsed: %s (%d detection row(s))",
            csv_out_path.name,
            len(detections),
        )

        if not detections:
            return []

        # Aggregate per species: keep best confidence segment as primary window & list all windows
        grouped: dict[str, dict[str, Any]] = {}
        for det in detections:
            key = det["common_name"].lower()
            if key not in grouped:
                grouped[key] = {
                    "common_name": det["common_name"],
                    "scientific_name": det["scientific_name"],
                    "best_confidence": det["confidence"],
                    "best_start": det["start_time_sec"],
                    "best_end": det["end_time_sec"],
                    "segments": [],
                }
            entry = grouped[key]
            entry["segments"].append(det)
            if det["confidence"] > entry["best_confidence"]:
                entry["best_confidence"] = det["confidence"]
                entry["best_start"] = det["start_time_sec"]
                entry["best_end"] = det["end_time_sec"]

        ranked = sorted(grouped.values(), key=lambda x: x["best_confidence"], reverse=True)[: self.top_k]
        candidates: list[PredictionCandidate] = []
        for idx, item in enumerate(ranked, start=1):
            top_segments = sorted(
                item["segments"],
                key=lambda s: (s["confidence"], -s["start_time_sec"]),
                reverse=True,
            )
            windows = ", ".join(
                f"{s['start_timestamp']}–{s['end_timestamp']} ({s['confidence'] * 100:.1f}%)"
                for s in top_segments[:4]
            )
            candidates.append(
                PredictionCandidate(
                    common_name=item["common_name"],
                    scientific_name=item["scientific_name"],
                    confidence=round(float(item["best_confidence"]), 4),
                    rank=idx,
                    start_time_sec=float(item["best_start"]),
                    end_time_sec=float(item["best_end"]),
                    rationale=f"BirdNET v3.0 detection window(s): {windows}",
                    extra_segments=top_segments,
                )
            )
        return candidates


class DemoAcousticClassifier(SpeciesClassifierAdapter):
    """
    Illustrative demonstration classifier (explicitly flagged `is_demo = True`).
    """

    model_name = "WildSound Demo Classifier"
    model_version = "0.1-demo (BirdNET-ready adapter)"
    is_demo = True

    _BAND_PROFILES = [
        (0, 620, [("Tawny Owl", "Strix aluco", 0.78), ("Gray Wolf", "Canis lupus", 0.14), ("Barn Owl", "Tyto alba", 0.08)]),
        (620, 1300, [("Common Woodpecker", "Dendrocopos major", 0.74), ("Natterjack Toad", "Epidalea calamita", 0.17), ("Tawny Owl", "Strix aluco", 0.09)]),
        (1300, 2150, [("Common Tree Frog", "Hyla arborea", 0.72), ("Eurasian Nightjar", "Caprimulgus europaeus", 0.19), ("Natterjack Toad", "Epidalea calamita", 0.09)]),
        (2150, 3250, [("European Robin", "Erithacus rubecula", 0.81), ("Eurasian Nightjar", "Caprimulgus europaeus", 0.12), ("Willow Warbler", "Phylloscopus trochilus", 0.07)]),
        (3250, 4400, [("Willow Warbler", "Phylloscopus trochilus", 0.76), ("European Robin", "Erithacus rubecula", 0.16), ("Mountain Cicada", "Cicadetta montana", 0.08)]),
        (4400, 24000, [("Mountain Cicada", "Cicadetta montana", 0.75), ("Willow Warbler", "Phylloscopus trochilus", 0.17), ("European Robin", "Erithacus rubecula", 0.08)]),
    ]

    def predict(
        self,
        audio_path: Path,
        duration_seconds: float,
        species_catalog: list[str],
        latitude: float | None = None,
        longitude: float | None = None,
        csv_out_path: Path | None = None,
    ) -> list[PredictionCandidate]:
        peak_hz = 2500.0
        centroid_hz = 2500.0
        feature_note = "default illustrative fallback (audio codec unavailable)"

        try:
            analysis = analyze_audio_file(audio_path, waveform_bins=64, spec_time_bins=32, spec_freq_bins=24)
            peak_hz = float(analysis.get("peak_frequency_hz", 2500.0))
            centroid_hz = float(analysis.get("spectral_centroid_hz", 2500.0))
            feature_note = f"peak {peak_hz:.0f} Hz, centroid {centroid_hz:.0f} Hz"
        except Exception:
            pass

        probe_hz = 0.65 * peak_hz + 0.35 * centroid_hz
        selected = self._BAND_PROFILES[3][2]
        for low, high, candidates in self._BAND_PROFILES:
            if low <= probe_hz < high:
                selected = candidates
                break

        end_t = round(max(0.5, duration_seconds), 2)
        results: list[PredictionCandidate] = []
        for idx, (sp_name, sci_name, conf) in enumerate(selected, start=1):
            results.append(
                PredictionCandidate(
                    common_name=sp_name,
                    scientific_name=sci_name,
                    confidence=round(conf, 3),
                    rank=idx,
                    start_time_sec=0.0,
                    end_time_sec=end_t,
                    rationale=f"DEMO prediction based on {feature_note}. Not a verified BirdNET detection.",
                )
            )
        return results


def get_classifier(
    backend: str = "birdnet",
    min_confidence: float = 0.1,
    top_k: int = 5,
) -> SpeciesClassifierAdapter:
    """Factory returning the configured classification adapter."""
    if backend == "birdnet":
        return BirdNETAdapter(min_confidence=min_confidence, top_k=top_k)
    if backend == "demo":
        return DemoAcousticClassifier()
    raise ValueError(f"Unsupported classifier backend: {backend}")


def _ensure_species_id(conn: sqlite3.Connection, common_name: str, scientific_name: str) -> int:
    """Return existing species ID or register a newly detected BirdNET species in SQLite."""
    row = conn.execute(
        "SELECT id FROM species WHERE lower(common_name) = lower(?) OR lower(scientific_name) = lower(?)",
        (common_name, scientific_name),
    ).fetchone()
    if row is not None:
        return int(row["id"])

    cur = conn.execute(
        """
        INSERT INTO species (common_name, scientific_name, taxonomic_group, conservation_status, description)
        VALUES (?, ?, 'Bird / Wildlife', 'Unknown', 'Registered automatically from BirdNET v3.0 detection.')
        """,
        (common_name, scientific_name),
    )
    return int(cur.lastrowid)


def run_classification_for_recording(
    conn: sqlite3.Connection,
    recording_id: int,
    audio_path: Path,
    backend: str = "birdnet",
    csv_out_path: Path | None = None,
    min_confidence: float = 0.1,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run the classification adapter on a recording and persist predictions in SQLite."""
    rec = conn.execute(
        "SELECT id, recording_code, duration_seconds, latitude, longitude FROM recordings WHERE id = ?",
        (recording_id,),
    ).fetchone()
    if rec is None:
        raise ValueError(f"Recording {recording_id} not found.")

    species_rows = conn.execute("SELECT id, common_name FROM species ORDER BY id").fetchall()
    species_names = [row["common_name"] for row in species_rows]

    adapter = get_classifier(backend=backend, min_confidence=min_confidence, top_k=top_k)
    candidates = adapter.predict(
        audio_path=audio_path,
        duration_seconds=float(rec["duration_seconds"] or 0.0),
        species_catalog=species_names,
        latitude=rec["latitude"],
        longitude=rec["longitude"],
        csv_out_path=csv_out_path,
    )

    csv_path = getattr(adapter, "last_csv_path", None)
    csv_path_str = str(csv_path) if csv_path else ""

    conn.execute("DELETE FROM predictions WHERE recording_id = ?", (recording_id,))
    for cand in candidates:
        sp_id = _ensure_species_id(conn, cand.common_name, cand.scientific_name)
        conn.execute(
            """
            INSERT INTO predictions (
                recording_id, species_id, confidence, rank,
                model_name, model_version, is_demo_prediction,
                start_time_sec, end_time_sec, rationale, csv_output_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                recording_id,
                sp_id,
                cand.confidence,
                cand.rank,
                adapter.model_name,
                adapter.model_version,
                1 if adapter.is_demo else 0,
                cand.start_time_sec,
                cand.end_time_sec,
                cand.rationale,
                csv_path_str,
            ),
        )
    conn.commit()
    logger.info(
        "Database insertion completed for recording %s (%d prediction(s))",
        rec["recording_code"],
        len(candidates),
    )

    predictions = get_predictions_for_recording(conn, recording_id)
    raw_detections = getattr(adapter, "last_raw_detections", [])

    return {
        "predictions": predictions,
        "raw_detections": raw_detections,
        "csv_path": csv_path_str or None,
        "csv_filename": csv_path.name if csv_path else None,
        "model_name": adapter.model_name,
        "model_version": adapter.model_version,
        "is_demo": adapter.is_demo,
        "analysis_status": (
            "completed" if predictions else "no_detections"
        ),
    }


_RATIONALE_WIN_RE = re.compile(
    r"(\d{2}:\d{2}(?:\.\d+)?)\s*[–-]\s*(\d{2}:\d{2}(?:\.\d+)?)\s*\((\d+(?:\.\d+)?)%\)"
)


def _locate_birdnet_csv(csv_path_str: str, recording_code: str) -> Path | None:
    """Resolve an existing BirdNET CSV output file on disk without modifying DB."""
    if csv_path_str:
        p = Path(csv_path_str)
        if p.exists() and p.is_file():
            return p

    if recording_code:
        out_dir = Path(__file__).resolve().parent.parent / "uploads" / "birdnet_outputs"
        if out_dir.exists():
            matches = sorted(out_dir.glob(f"{recording_code}_*_birdnet.csv"))
            if matches:
                return matches[0]
    return None


def _load_csv_windows_by_species(csv_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Read actual species detection windows directly from a BirdNET CSV file."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_species = (row.get("species_name") or "").strip()
            if not raw_species:
                continue
            common_name, scientific_name = _split_birdnet_species_label(raw_species)
            start_sec = _parse_birdnet_timestamp(row.get("start_time", "0"))
            end_sec = _parse_birdnet_timestamp(row.get("end_time", "0"))
            conf = round(float(row.get("confidence", 0.0)), 4)
            win = {
                "start_time_sec": start_sec,
                "end_time_sec": end_sec,
                "start_timestamp": _format_timestamp(start_sec),
                "end_timestamp": _format_timestamp(end_sec),
                "confidence": conf,
            }
            grouped.setdefault(common_name.lower(), []).append(win)
            if scientific_name and scientific_name.lower() != common_name.lower():
                grouped.setdefault(scientific_name.lower(), []).append(win)
    return grouped


def _parse_rationale_windows(rationale: str) -> list[dict[str, Any]]:
    """Fallback parser for window intervals listed inside a prediction rationale string."""
    windows: list[dict[str, Any]] = []
    for start_s, end_s, pct_s in _RATIONALE_WIN_RE.findall(rationale or ""):
        s_sec = _parse_birdnet_timestamp(start_s)
        e_sec = _parse_birdnet_timestamp(end_s)
        windows.append(
            {
                "start_time_sec": s_sec,
                "end_time_sec": e_sec,
                "start_timestamp": _format_timestamp(s_sec),
                "end_timestamp": _format_timestamp(e_sec),
                "confidence": round(float(pct_s) / 100.0, 4),
            }
        )
    return windows


def get_predictions_for_recording(conn: sqlite3.Connection, recording_id: int) -> list[dict[str, Any]]:
    """Return all ranked predictions joined with species metadata and verified detection windows."""
    rec_row = conn.execute(
        "SELECT recording_code FROM recordings WHERE id = ?",
        (recording_id,),
    ).fetchone()
    recording_code = rec_row["recording_code"] if rec_row else ""

    rows = conn.execute(
        """
        SELECT
            p.id, p.recording_id, p.species_id, p.confidence, p.rank,
            p.model_name, p.model_version, p.is_demo_prediction,
            p.start_time_sec, p.end_time_sec, p.rationale, p.csv_output_path, p.created_at,
            s.common_name, s.scientific_name, s.taxonomic_group
        FROM predictions p
        JOIN species s ON s.id = p.species_id
        WHERE p.recording_id = ?
        ORDER BY p.rank ASC, p.confidence DESC
        """,
        (recording_id,),
    ).fetchall()

    csv_windows_map: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        csv_file = _locate_birdnet_csv(row["csv_output_path"] or "", recording_code)
        if csv_file is not None:
            csv_windows_map = _load_csv_windows_by_species(csv_file)
            break

    result = []
    for row in rows:
        item = dict(row)
        common_key = (item.get("common_name") or "").lower()
        sci_key = (item.get("scientific_name") or "").lower()

        windows = list(csv_windows_map.get(common_key) or csv_windows_map.get(sci_key) or [])
        if not windows:
            windows = _parse_rationale_windows(item.get("rationale") or "")
            stored_start = float(item.get("start_time_sec") or 0.0)
            stored_end = float(item.get("end_time_sec") or 0.0)
            if stored_end > stored_start:
                already_present = any(
                    abs(w["start_time_sec"] - stored_start) < 0.05
                    and abs(w["end_time_sec"] - stored_end) < 0.05
                    for w in windows
                )
                if not already_present:
                    windows.append(
                        {
                            "start_time_sec": stored_start,
                            "end_time_sec": stored_end,
                            "start_timestamp": _format_timestamp(stored_start),
                            "end_timestamp": _format_timestamp(stored_end),
                            "confidence": round(float(item.get("confidence") or 0.0), 4),
                        }
                    )

        if not windows:
            s_sec = float(item.get("start_time_sec") or 0.0)
            e_sec = float(item.get("end_time_sec") or 0.0)
            windows = [
                {
                    "start_time_sec": s_sec,
                    "end_time_sec": e_sec,
                    "start_timestamp": _format_timestamp(s_sec),
                    "end_timestamp": _format_timestamp(e_sec),
                    "confidence": round(float(item.get("confidence") or 0.0), 4),
                }
            ]

        # Deduplicate identical windows keeping highest confidence, then sort by confidence desc
        deduped: dict[tuple[float, float], dict[str, Any]] = {}
        for w in windows:
            key = (round(float(w["start_time_sec"]), 2), round(float(w["end_time_sec"]), 2))
            if key not in deduped or w["confidence"] > deduped[key]["confidence"]:
                deduped[key] = dict(w)

        sorted_windows = sorted(
            deduped.values(),
            key=lambda w: (w["confidence"], -w["start_time_sec"]),
            reverse=True,
        )

        # Best window (highest confidence) is guaranteed to belong to this species
        best_win = sorted_windows[0]
        for idx, w in enumerate(sorted_windows):
            w["is_best"] = idx == 0

        item["detection_windows"] = sorted_windows
        item["play_start_sec"] = best_win["start_time_sec"]
        item["play_end_sec"] = best_win["end_time_sec"]
        item["play_start_timestamp"] = best_win["start_timestamp"]
        item["play_end_timestamp"] = best_win["end_timestamp"]
        item["start_timestamp"] = best_win["start_timestamp"]
        item["end_timestamp"] = best_win["end_timestamp"]
        result.append(item)
    return result
