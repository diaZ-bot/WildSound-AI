"""SQLite database connection, initialization, and demonstration dataset seeding."""

import math
import sqlite3
import wave
from pathlib import Path
from typing import Any

import numpy as np
from flask import current_app, g


def get_db() -> sqlite3.Connection:
    """Return a per-request SQLite connection with row factory and foreign keys enabled."""
    if "db" not in g:
        db_path = Path(current_app.config["DATABASE_PATH"])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        g.db = conn
    return g.db


def close_db(_error: Any = None) -> None:
    """Close the per-request database connection if open."""
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db(app) -> None:
    """Create database tables if missing and seed initial demonstration data if empty."""
    db_path = Path(app.config["DATABASE_PATH"])
    db_path.parent.mkdir(parents=True, exist_ok=True)
    upload_dir = Path(app.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)

    schema_sql = Path(app.config["SCHEMA_PATH"]).read_text(encoding="utf-8")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        conn.executescript(schema_sql)
        _apply_safe_migrations(conn)
        count = conn.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]
        if count == 0:
            _seed_demonstration_data(conn, upload_dir)
        conn.commit()
    finally:
        conn.close()


def _apply_safe_migrations(conn: sqlite3.Connection) -> None:
    """Apply idempotent, non-destructive column migrations to existing SQLite databases."""
    pred_cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
    }
    if "csv_output_path" not in pred_cols:
        conn.execute("ALTER TABLE predictions ADD COLUMN csv_output_path TEXT DEFAULT ''")


def _write_demo_wav(path: Path, samples: np.ndarray, sample_rate: int = 22050) -> int:
    """Normalize mono float samples to 16-bit PCM WAV and return file size in bytes."""
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(samples))) if samples.size else 1.0
    if peak > 0:
        samples = samples / max(peak, 1.0) * 0.85
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path.stat().st_size


def _synthesize_bioacoustic_sample(profile: str, duration: float = 4.5, sr: int = 22050) -> np.ndarray:
    """Generate distinct realistic acoustic signatures for demonstration recordings."""
    rng = np.random.default_rng(abs(hash(profile)) % (2**32))
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    signal = rng.normal(0.0, 0.015, size=t.shape)

    if profile == "robin":
        # Melodic sweeping whistles in 2.2 - 4.4 kHz
        for start, dur, f0, f1 in [
            (0.3, 0.45, 2400, 3800),
            (0.9, 0.35, 3600, 2700),
            (1.6, 0.55, 2500, 4200),
            (2.5, 0.40, 3900, 2900),
            (3.3, 0.60, 2600, 4300),
        ]:
            mask = (t >= start) & (t <= start + dur)
            lt = (t[mask] - start) / dur
            env = np.maximum(0.0, np.sin(np.pi * lt)) ** 1.4
            freq = f0 + (f1 - f0) * lt + 90 * np.sin(2 * np.pi * 11 * lt)
            phase = 2 * np.pi * np.cumsum(freq) / sr
            signal[mask] += 0.45 * env * (np.sin(phase) + 0.22 * np.sin(2 * phase))
    elif profile == "owl":
        # Low-frequency rhythmic hoots around 380-460 Hz
        for start, dur in [(0.4, 0.55), (1.3, 0.28), (1.8, 0.75), (3.1, 0.65)]:
            mask = (t >= start) & (t <= start + dur)
            lt = (t[mask] - start) / dur
            env = np.maximum(0.0, np.sin(np.pi * lt)) ** 1.2
            freq = 430.0 - 45.0 * lt
            phase = 2 * np.pi * np.cumsum(freq) / sr
            signal[mask] += 0.55 * env * (np.sin(phase) + 0.15 * np.sin(2 * phase))
    elif profile == "frog":
        # Pulsed amphibian chorus bursts centered around 1.4 - 2.1 kHz
        for start in [0.25, 1.05, 1.85, 2.7, 3.45]:
            for pulse in range(5):
                p0 = start + pulse * 0.085
                dur = 0.055
                mask = (t >= p0) & (t <= p0 + dur)
                lt = (t[mask] - p0) / dur
                env = np.sin(np.pi * lt)
                signal[mask] += 0.48 * env * (
                    np.sin(2 * np.pi * 1650 * t[mask]) + 0.4 * np.sin(2 * np.pi * 2350 * t[mask])
                )
    elif profile == "woodpecker":
        # Rapid percussive drumming broadband impulses + 3 kHz call
        for burst_start in [0.4, 1.7, 3.0]:
            for tap in range(11):
                tap_t = burst_start + tap * 0.045
                mask = (t >= tap_t) & (t <= tap_t + 0.025)
                lt = (t[mask] - tap_t) / 0.025
                env = np.exp(-8.0 * lt)
                signal[mask] += 0.6 * env * (
                    np.sin(2 * np.pi * 780 * t[mask]) + 0.5 * rng.normal(0, 0.5, size=lt.shape)
                )
        mask = (t >= 2.3) & (t <= 2.75)
        lt = (t[mask] - 2.3) / 0.45
        signal[mask] += 0.35 * np.sin(np.pi * lt) * np.sin(2 * np.pi * 3100 * t[mask])
    elif profile == "cicada":
        # High-frequency modulated stridulation 4.2 - 5.8 kHz
        env_mod = 0.5 * (1.0 + np.sin(2 * np.pi * 3.5 * t))
        carrier = np.sin(2 * np.pi * 4850 * t + 1.8 * np.sin(2 * np.pi * 42 * t))
        burst_gate = ((t > 0.3) & (t < 2.1)) | ((t > 2.5) & (t < 4.2))
        signal[burst_gate] += 0.38 * env_mod[burst_gate] * carrier[burst_gate]
    elif profile == "warbler":
        # Rapid trills 3.2 - 5.4 kHz
        for i in range(18):
            p0 = 0.25 + i * 0.21
            dur = 0.14
            if p0 + dur > duration:
                break
            mask = (t >= p0) & (t <= p0 + dur)
            lt = (t[mask] - p0) / dur
            env = np.sin(np.pi * lt)
            freq = 3400 + 1700 * np.sin(2 * np.pi * 6 * lt)
            phase = 2 * np.pi * np.cumsum(freq) / sr
            signal[mask] += 0.42 * env * np.sin(phase)
    elif profile == "wolf":
        # Harmonic howl rising and falling 320 -> 580 -> 410 Hz
        mask = (t >= 0.5) & (t <= 3.9)
        lt = (t[mask] - 0.5) / 3.4
        s_env = np.maximum(0.0, np.sin(np.pi * lt))
        env = s_env ** 0.8
        freq = 320 + 260 * (s_env ** 1.3)
        phase = 2 * np.pi * np.cumsum(freq) / sr
        signal[mask] += 0.45 * env * (
            np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)
        )
    else:
        # Nightjar / general forest call around 1.9 kHz
        for i in range(10):
            p0 = 0.3 + i * 0.38
            dur = 0.22
            mask = (t >= p0) & (t <= p0 + dur)
            lt = (t[mask] - p0) / dur
            env = np.sin(np.pi * lt)
            freq = 1850 + 350 * lt
            phase = 2 * np.pi * np.cumsum(freq) / sr
            signal[mask] += 0.4 * env * np.sin(phase)

    return signal


def _seed_demonstration_data(conn: sqlite3.Connection, upload_dir: Path) -> None:
    """Populate initial species catalog, reviewers, demonstration recordings, predictions, and reviews."""
    species_seed = [
        ("European Robin", "Erithacus rubecula", "Bird", "Least Concern", "Melodic territorial song across woodland edges."),
        ("Tawny Owl", "Strix aluco", "Bird", "Least Concern", "Nocturnal low-frequency hooting calls."),
        ("Common Woodpecker", "Dendrocopos major", "Bird", "Least Concern", "Distinctive rapid drumming on resonant timber."),
        ("Willow Warbler", "Phylloscopus trochilus", "Bird", "Least Concern", "Descending liquid cadence in deciduous canopies."),
        ("Common Tree Frog", "Hyla arborea", "Amphibian", "Near Threatened", "Pulsed evening breeding chorus near wetlands."),
        ("Mountain Cicada", "Cicadetta montana", "Insect", "Least Concern", "High-frequency modulated stridulation in sunlit clearings."),
        ("Gray Wolf", "Canis lupus", "Mammal", "Least Concern", "Harmonic long-range pack vocalizations."),
        ("Eurasian Nightjar", "Caprimulgus europaeus", "Bird", "Least Concern", "Crepuscular churring vocalizations over heathland."),
        ("Barn Owl", "Tyto alba", "Bird", "Least Concern", "Rasping nocturnal screech in open grassland."),
        ("Natterjack Toad", "Epidalea calamita", "Amphibian", "Vulnerable", "Loud rasping chorus from shallow seasonal pools."),
    ]
    conn.executemany(
        """
        INSERT INTO species (common_name, scientific_name, taxonomic_group, conservation_status, description)
        VALUES (?, ?, ?, ?, ?)
        """,
        species_seed,
    )

    species_map = {
        row["common_name"]: row["id"]
        for row in conn.execute("SELECT id, common_name FROM species").fetchall()
    }

    reviewers_seed = [
        ("Dr. Elena Vance", "Lead Bioacoustician", "WildSound Ecological Station", "e.vance@wildsound.org"),
        ("Marcus Thorne", "Field Ornithologist", "Northern Canopy Survey", "m.thorne@wildsound.org"),
        ("Dr. Priya Nair", "Acoustic Ecologist", "Wetland Biodiversity Lab", "p.nair@wildsound.org"),
    ]
    conn.executemany(
        """
        INSERT INTO reviewers (name, role, institution, email)
        VALUES (?, ?, ?, ?)
        """,
        reviewers_seed,
    )
    reviewer_map = {
        row["name"]: row["id"]
        for row in conn.execute("SELECT id, name FROM reviewers").fetchall()
    }

    demo_recordings = [
        {
            "code": "WS-DEMO-001",
            "title": "Dawn Chorus — Sector A4 Transect",
            "profile": "robin",
            "filename": "demo_ws_001_robin.wav",
            "location": "Kielder Forest Reserve — Plot A4",
            "lat": 55.2314,
            "lon": -2.5812,
            "date": "2026-11-28",
            "habitat": "Mixed Conifer & Birch Edge",
            "device": "AudioMoth v1.2 (22.05 kHz)",
            "notes": "Clear morning recording with low wind interference.",
            "status": "approved",
            "validated_species": "European Robin",
            "preds": [
                ("European Robin", 0.91, 1, "Demo acoustic signature match in 2.4–4.3 kHz melodic sweep band."),
                ("Willow Warbler", 0.06, 2, "Secondary candidate due to overlapping mid-high harmonic whistle."),
                ("Eurasian Nightjar", 0.03, 3, "Low-probability residual acoustic overlap."),
            ],
            "review": ("Dr. Elena Vance", "European Robin", "European Robin", "approve", "approved", "Distinctive descending and rising phrases match Erithacus rubecula."),
        },
        {
            "code": "WS-DEMO-002",
            "title": "Nocturnal Canopy Survey — Ridge 2",
            "profile": "owl",
            "filename": "demo_ws_002_tawny_owl.wav",
            "location": "Białowieża Monitoring Grid — Ridge 2",
            "lat": 52.7011,
            "lon": 23.8519,
            "date": "2026-11-30",
            "habitat": "Old-Growth Oak Woodland",
            "device": "Wildlife Acoustics SM4",
            "notes": "Recorded at 23:40 local time; calm conditions.",
            "status": "approved",
            "validated_species": "Tawny Owl",
            "preds": [
                ("Tawny Owl", 0.87, 1, "Demo match for 380–450 Hz sustained nocturnal hoot pattern."),
                ("Barn Owl", 0.08, 2, "Alternative nocturnal raptor candidate."),
                ("Gray Wolf", 0.05, 3, "Low-frequency harmonic energy overlap."),
            ],
            "review": ("Marcus Thorne", "Tawny Owl", "Tawny Owl", "approve", "approved", "Classic quavering hoot sequence confirmed."),
        },
        {
            "code": "WS-DEMO-003",
            "title": "Marsh Perimeter — Dusk Chorus",
            "profile": "frog",
            "filename": "demo_ws_003_tree_frog.wav",
            "location": "Wicken Fen Wetland — South Ditch",
            "lat": 52.3095,
            "lon": 0.2814,
            "date": "2026-12-02",
            "habitat": "Reedbed & Seasonal Marsh",
            "device": "AudioMoth v1.2 (22.05 kHz)",
            "notes": "Dense evening chorus near shallow standing water.",
            "status": "corrected",
            "validated_species": "Common Tree Frog",
            "preds": [
                ("Natterjack Toad", 0.64, 1, "Demo top guess based on pulsed amphibian chorus cadence."),
                ("Common Tree Frog", 0.31, 2, "Secondary candidate with strong 1.65 kHz pulse bursts."),
                ("Mountain Cicada", 0.05, 3, "Broadband rhythmic pulse similarity."),
            ],
            "review": ("Dr. Priya Nair", "Natterjack Toad", "Common Tree Frog", "correct", "corrected", "Corrected from Natterjack Toad; pulse rate and 1.65 kHz peak match Hyla arborea."),
        },
        {
            "code": "WS-DEMO-004",
            "title": "Timberline Drumming — Station B1",
            "profile": "woodpecker",
            "filename": "demo_ws_004_woodpecker.wav",
            "location": "Black Forest Plot B1",
            "lat": 48.3210,
            "lon": 8.1520,
            "date": "2026-12-04",
            "habitat": "Montane Spruce Forest",
            "device": "Frontier Labs BAR-LT",
            "notes": "Three rapid drumming bouts captured in 4.5s window.",
            "status": "pending",
            "validated_species": None,
            "preds": [
                ("Common Woodpecker", 0.84, 1, "Demo match for rapid broadband percussive drumming intervals."),
                ("Eurasian Nightjar", 0.11, 2, "Secondary pulsed temporal envelope match."),
                ("European Robin", 0.05, 3, "Single high-frequency call note at 2.4s."),
            ],
            "review": None,
        },
        {
            "code": "WS-DEMO-005",
            "title": "Dry Meadow Clearing — Midday",
            "profile": "cicada",
            "filename": "demo_ws_005_cicada.wav",
            "location": "Provence Limestone Scrub — Zone 7",
            "lat": 43.9122,
            "lon": 5.3418,
            "date": "2026-12-06",
            "habitat": "Mediterranean Garrigue",
            "device": "AudioMoth v1.2",
            "notes": "Strong high-frequency stridulation in warm midday air.",
            "status": "uncertain",
            "validated_species": None,
            "preds": [
                ("Mountain Cicada", 0.58, 1, "Demo match for 4.8 kHz modulated stridulation band."),
                ("Willow Warbler", 0.29, 2, "Overlapping high-frequency energy band."),
                ("Common Tree Frog", 0.13, 3, "Amplitude modulation envelope similarity."),
            ],
            "review": ("Marcus Thorne", "Mountain Cicada", None, "uncertain", "uncertain", "High background wind harmonics make exact cicada species call borderline."),
        },
        {
            "code": "WS-DEMO-006",
            "title": "Canopy Transect — Dawn Window 2",
            "profile": "warbler",
            "filename": "demo_ws_006_warbler.wav",
            "location": "New Forest Enclosure — Grid C3",
            "lat": 50.8712,
            "lon": -1.6125,
            "date": "2026-12-08",
            "habitat": "Deciduous Birch & Oak",
            "device": "Wildlife Acoustics SM4",
            "notes": "Rapid cascading trills between 3.4 and 5.1 kHz.",
            "status": "pending",
            "validated_species": None,
            "preds": [
                ("Willow Warbler", 0.79, 1, "Demo match for rapid 3.4–5.1 kHz trill modulation."),
                ("European Robin", 0.15, 2, "Alternative passerine vocalization candidate."),
                ("Mountain Cicada", 0.06, 3, "High-frequency energy overlap."),
            ],
            "review": None,
        },
        {
            "code": "WS-DEMO-007",
            "title": "Alpine Valley — Midnight Array",
            "profile": "wolf",
            "filename": "demo_ws_007_wolf.wav",
            "location": "Carpathian Ridge Sensor 09",
            "lat": 45.5920,
            "lon": 25.1204,
            "date": "2026-12-10",
            "habitat": "Subalpine Ridge",
            "device": "Frontier Labs BAR-LT",
            "notes": "Distant harmonic vocalization across valley.",
            "status": "expert_review",
            "validated_species": None,
            "preds": [
                ("Gray Wolf", 0.69, 1, "Demo match for 320–580 Hz harmonic sweep."),
                ("Tawny Owl", 0.21, 2, "Low-frequency nocturnal candidate."),
                ("Barn Owl", 0.10, 3, "Secondary nocturnal acoustic match."),
            ],
            "review": ("Dr. Elena Vance", "Gray Wolf", None, "expert_review", "expert_review", "Escalated to carnivore specialist to rule out domestic canine echo."),
        },
        {
            "code": "WS-DEMO-008",
            "title": "Heathland Crepuscular Node 4",
            "profile": "nightjar",
            "filename": "demo_ws_008_nightjar.wav",
            "location": "Dorset Heathland — Node 04",
            "lat": 50.7310,
            "lon": -2.0110,
            "date": "2026-12-12",
            "habitat": "Lowland Heather & Pine",
            "device": "AudioMoth v1.2",
            "notes": "Dusk sample collected at 20:15.",
            "status": "pending",
            "validated_species": None,
            "preds": [
                ("Eurasian Nightjar", 0.74, 1, "Demo match for rhythmic 1.85–2.2 kHz crepuscular bursts."),
                ("Common Tree Frog", 0.18, 2, "Pulsed mid-frequency similarity."),
                ("Common Woodpecker", 0.08, 3, "Repetitive transient cadence."),
            ],
            "review": None,
        },
    ]

    sr = 22050
    duration = 4.5
    for rec in demo_recordings:
        wav_path = upload_dir / rec["filename"]
        samples = _synthesize_bioacoustic_sample(rec["profile"], duration=duration, sr=sr)
        size_bytes = _write_demo_wav(wav_path, samples, sample_rate=sr)
        validated_id = species_map[rec["validated_species"]] if rec["validated_species"] else None

        cur = conn.execute(
            """
            INSERT INTO recordings (
                recording_code, title, filename, original_filename, file_format,
                file_size_bytes, duration_seconds, sample_rate, channels,
                location, latitude, longitude, recorded_date, habitat,
                device_info, notes, validation_status, validated_species_id,
                ground_truth_species_id, is_demo, uploaded_at, updated_at
            ) VALUES (?, ?, ?, ?, 'wav', ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 1, ?, ?)
            """,
            (
                rec["code"],
                rec["title"],
                rec["filename"],
                rec["filename"],
                size_bytes,
                duration,
                sr,
                rec["location"],
                rec["lat"],
                rec["lon"],
                rec["date"],
                rec["habitat"],
                rec["device"],
                rec["notes"],
                rec["status"],
                validated_id,
                f"{rec['date']} 09:30:00",
                f"{rec['date']} 10:15:00",
            ),
        )
        rec_id = cur.lastrowid

        top_pred_id = None
        top_species_id = None
        for sp_name, conf, rank, rationale in rec["preds"]:
            sp_id = species_map[sp_name]
            p_cur = conn.execute(
                """
                INSERT INTO predictions (
                    recording_id, species_id, confidence, rank,
                    model_name, model_version, is_demo_prediction,
                    start_time_sec, end_time_sec, rationale
                ) VALUES (?, ?, ?, ?, 'WildSound Demo Classifier', '0.1-demo (BirdNET-ready adapter)', 1, 0.0, ?, ?)
                """,
                (rec_id, sp_id, conf, rank, duration, rationale),
            )
            if rank == 1:
                top_pred_id = p_cur.lastrowid
                top_species_id = sp_id

        if rec["review"] is not None:
            rev_name, _orig_sp, corr_sp, action, status, rev_notes = rec["review"]
            conn.execute(
                """
                INSERT INTO reviews (
                    recording_id, reviewer_id, reviewer_name,
                    original_prediction_id, original_species_id, corrected_species_id,
                    action, validation_status, notes, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    reviewer_map.get(rev_name),
                    rev_name,
                    top_pred_id,
                    top_species_id,
                    species_map[corr_sp] if corr_sp else None,
                    action,
                    status,
                    rev_notes,
                    f"{rec['date']} 11:00:00",
                ),
            )
