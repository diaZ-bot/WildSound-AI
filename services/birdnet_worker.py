"""Standalone BirdNET v3.0 worker process.

Runs BirdNET inference inside an isolated `if __name__ == "__main__"` process so
Windows multiprocessing (`spawn`) never re-imports the Flask web app.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

from services.audio_service import load_audio_mono

SUPPORTED_BIRDNET_EXTS = {".wav", ".flac", ".mp3", ".ogg"}


def _convert_to_temp_wav(audio_path: Path) -> Path:
    """Convert unsupported container formats (e.g. .m4a) to a temporary PCM WAV file."""
    y, sr, _ = load_audio_mono(audio_path, target_sr=32000)
    pcm = np.clip(y * 32767.0, -32768, 32767).astype(np.int16)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    with wave.open(str(tmp_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return tmp_path


def run_birdnet_inference(
    audio_path: Path,
    csv_out: Path,
    min_confidence: float = 0.1,
    top_k: int = 5,
) -> dict:
    """Execute BirdNET acoustic v3.0 model on `audio_path` and write detections to `csv_out`."""
    import birdnet

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    temp_wav: Path | None = None
    target_path = audio_path
    if audio_path.suffix.lower() not in SUPPORTED_BIRDNET_EXTS:
        temp_wav = _convert_to_temp_wav(audio_path)
        target_path = temp_wav

    try:
        model = birdnet.load("acoustic", "3.0", "pt")
        result = model.predict(
            target_path,
            top_k=top_k,
            n_producers=1,
            n_workers=1,
            default_confidence_threshold=min_confidence,
            device="CPU",
        )
        result.to_csv(csv_out, silent=True)
        return {
            "status": "ok",
            "csv_path": str(csv_out),
            "model_name": "BirdNET-Analyzer",
            "model_version": "3.0 (PyTorch)",
        }
    finally:
        if temp_wav is not None and temp_wav.exists():
            temp_wav.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run BirdNET inference on one audio file.")
    parser.add_argument("--audio", required=True, help="Path to audio recording")
    parser.add_argument("--csv-out", required=True, help="Output CSV path")
    parser.add_argument("--min-conf", type=float, default=0.1, help="Minimum confidence threshold")
    parser.add_argument("--top-k", type=int, default=5, help="Top K classes per segment")
    args = parser.parse_args()

    try:
        info = run_birdnet_inference(
            audio_path=Path(args.audio),
            csv_out=Path(args.csv_out),
            min_confidence=args.min_conf,
            top_k=args.top_k,
        )
        print(json.dumps(info))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
