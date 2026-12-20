"""Configuration settings for WildSound AI."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Application configuration."""

    APP_NAME = "WildSound AI"
    APP_SUBTITLE = "ASIP Problem B11 — Identifying Species by Sound"
    SECRET_KEY = os.environ.get("WILDSOUND_SECRET_KEY", "wildsound-dev-research-key")

    DATABASE_PATH = Path(
        os.environ.get("WILDSOUND_DB_PATH", str(BASE_DIR / "database" / "wildsound.db"))
    )
    SCHEMA_PATH = BASE_DIR / "database" / "schema.sql"
    UPLOAD_FOLDER = Path(
        os.environ.get("WILDSOUND_UPLOAD_DIR", str(BASE_DIR / "uploads"))
    )
    BIRDNET_OUTPUT_FOLDER = Path(
        os.environ.get("WILDSOUND_BIRDNET_OUT", str(BASE_DIR / "uploads" / "birdnet_outputs"))
    )

    # Upload constraints
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB
    ALLOWED_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "m4a"}

    # Audio analysis defaults
    DEFAULT_SAMPLE_RATE = 22050
    WAVEFORM_BINS = 280
    SPECTROGRAM_TIME_BINS = 160
    SPECTROGRAM_FREQ_BINS = 80

    # Classification adapter mode ('birdnet' | 'demo')
    CLASSIFIER_BACKEND = os.environ.get("WILDSOUND_CLASSIFIER", "birdnet")
    BIRDNET_MIN_CONFIDENCE = float(os.environ.get("WILDSOUND_BIRDNET_MIN_CONF", "0.1"))
    BIRDNET_TOP_K = int(os.environ.get("WILDSOUND_BIRDNET_TOP_K", "5"))

    # Bulk Xeno-canto import paths
    XENO_CANTO_AUDIO_DIR = Path(
        os.environ.get("WILDSOUND_XC_AUDIO_DIR", str(BASE_DIR / "data" / "xeno_canto" / "audio"))
    )
    XENO_CANTO_METADATA_CSV = Path(
        os.environ.get("WILDSOUND_XC_METADATA_CSV", str(BASE_DIR / "data" / "xeno_canto" / "metadata.csv"))
    )
    DATABASE_BACKUP_DIR = Path(
        os.environ.get("WILDSOUND_DB_BACKUP_DIR", str(BASE_DIR / "database" / "backups"))
    )
