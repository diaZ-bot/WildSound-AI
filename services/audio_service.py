"""Audio inspection, metadata extraction, waveform, spectrogram, and frequency analysis."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np

try:
    import librosa
except ImportError:  # pragma: no cover - fallback if librosa unavailable
    librosa = None

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None

try:
    from scipy import signal as scipy_signal
except ImportError:  # pragma: no cover
    scipy_signal = None


def allowed_file(filename: str, allowed_extensions: set[str]) -> bool:
    """Return True if filename has a supported audio extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions


def get_extension(filename: str) -> str:
    """Return lowercase extension without leading dot."""
    return filename.rsplit(".", 1)[1].lower() if "." in filename else ""


def load_audio_mono(file_path: Path, target_sr: int = 22050) -> tuple[np.ndarray, int, int]:
    """
    Load an audio file as a mono float32 numpy array.

    Returns:
        (samples, sample_rate, original_channels)
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    original_channels = 1
    if sf is not None:
        try:
            info = sf.info(str(file_path))
            original_channels = max(1, int(info.channels))
        except Exception:
            pass

    if librosa is not None:
        try:
            y, sr = librosa.load(str(file_path), sr=target_sr, mono=True)
            return y.astype(np.float32), int(sr), original_channels
        except Exception as exc:
            if file_path.suffix.lower() != ".wav":
                raise RuntimeError(
                    f"Unable to decode '{file_path.suffix}' audio with installed codecs: {exc}"
                ) from exc

    # Native WAV fallback
    if file_path.suffix.lower() == ".wav":
        with wave.open(str(file_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        original_channels = n_channels
        if sampwidth == 1:
            data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 2:
            data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise RuntimeError(f"Unsupported WAV sample width: {sampwidth} bytes")

        if n_channels > 1:
            data = data.reshape(-1, n_channels).mean(axis=1)
        return data, int(sr), original_channels

    raise RuntimeError(
        "Audio decoding requires librosa/soundfile/ffmpeg support for non-WAV formats."
    )


def extract_audio_metadata(file_path: Path, default_sr: int = 22050) -> dict[str, Any]:
    """Extract duration, sample rate, channels, and file size from an uploaded audio file."""
    size_bytes = file_path.stat().st_size
    try:
        y, sr, channels = load_audio_mono(file_path, target_sr=default_sr)
        duration = round(float(len(y) / sr), 3) if sr > 0 else 0.0
        return {
            "duration_seconds": duration,
            "sample_rate": sr,
            "channels": channels,
            "file_size_bytes": size_bytes,
            "decodable": True,
            "decode_warning": None,
        }
    except Exception as exc:
        # Store upload cleanly even if system lacks optional codec (e.g. m4a without ffmpeg)
        return {
            "duration_seconds": 0.0,
            "sample_rate": default_sr,
            "channels": 1,
            "file_size_bytes": size_bytes,
            "decodable": False,
            "decode_warning": str(exc),
        }


def _downsample_2d(matrix: np.ndarray, target_rows: int, target_cols: int) -> np.ndarray:
    """Downsample a 2D array via block averaging for responsive browser rendering."""
    rows, cols = matrix.shape
    row_bins = np.array_split(np.arange(rows), min(target_rows, rows))
    row_reduced = np.vstack([matrix[idx].mean(axis=0) for idx in row_bins])
    col_bins = np.array_split(np.arange(cols), min(target_cols, cols))
    col_reduced = np.column_stack([row_reduced[:, idx].mean(axis=1) for idx in col_bins])
    return col_reduced


def analyze_audio_file(
    file_path: Path,
    target_sr: int = 22050,
    waveform_bins: int = 280,
    spec_time_bins: int = 160,
    spec_freq_bins: int = 80,
) -> dict[str, Any]:
    """
    Compute real waveform envelope, STFT spectrogram (dB), average frequency spectrum,
    and acoustic summary metrics from an audio file.
    """
    y, sr, channels = load_audio_mono(file_path, target_sr=target_sr)
    if y.size == 0:
        raise ValueError("Audio file contains zero samples.")

    duration = float(len(y) / sr)

    # 1. Waveform min/max envelope + RMS per bin
    actual_bins = min(waveform_bins, len(y))
    chunks = np.array_split(y, actual_bins)
    waveform_min = [round(float(np.min(c)), 4) for c in chunks]
    waveform_max = [round(float(np.max(c)), 4) for c in chunks]
    waveform_rms = [round(float(np.sqrt(np.mean(c**2))), 4) for c in chunks]
    waveform_times = [
        round(float((i + 0.5) * duration / actual_bins), 3) for i in range(actual_bins)
    ]

    # 2. STFT Spectrogram in dB
    n_fft = min(1024, max(256, 2 ** int(np.floor(np.log2(max(256, len(y) // 4))))))
    hop_length = max(128, n_fft // 4)

    if librosa is not None:
        stft_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
        spec_db = librosa.amplitude_to_db(stft_mag, ref=np.max)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))
    elif scipy_signal is not None:
        freqs, _times, Zxx = scipy_signal.stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_length)
        stft_mag = np.abs(Zxx)
        ref = max(float(np.max(stft_mag)), 1e-10)
        spec_db = 20.0 * np.log10(np.maximum(stft_mag, 1e-10) / ref)
        mag_sum = np.sum(stft_mag, axis=0) + 1e-10
        centroid = float(np.mean((freqs[:, None] * stft_mag).sum(axis=0) / mag_sum))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.float32)))))
    else:
        # Pure NumPy STFT fallback
        step = hop_length
        window = np.hanning(n_fft)
        frames = [
            np.abs(np.fft.rfft(y[i : i + n_fft] * window))
            for i in range(0, max(1, len(y) - n_fft + 1), step)
        ]
        stft_mag = np.column_stack(frames) if frames else np.abs(np.fft.rfft(y, n=n_fft))[:, None]
        ref = max(float(np.max(stft_mag)), 1e-10)
        spec_db = 20.0 * np.log10(np.maximum(stft_mag, 1e-10) / ref)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        mag_sum = np.sum(stft_mag, axis=0) + 1e-10
        centroid = float(np.mean((freqs[:, None] * stft_mag).sum(axis=0) / mag_sum))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.float32)))))

    spec_db = np.clip(spec_db, -80.0, 0.0)
    down_spec = _downsample_2d(spec_db, spec_freq_bins, spec_time_bins)

    # Average frequency power spectrum (downsampled to 64 bins for bar/line chart)
    mean_mag = np.mean(stft_mag, axis=1)
    peak_freq_hz = float(freqs[int(np.argmax(mean_mag))]) if freqs.size else 0.0
    freq_bins_idx = np.array_split(np.arange(len(freqs)), min(64, len(freqs)))
    spectrum_freqs_hz = [round(float(freqs[idx].mean()), 1) for idx in freq_bins_idx]
    mean_db_profile = np.mean(spec_db, axis=1)
    spectrum_db = [round(float(mean_db_profile[idx].mean()), 2) for idx in freq_bins_idx]

    rms_overall = float(np.sqrt(np.mean(y**2)))
    peak_amp = float(np.max(np.abs(y)))

    return {
        "duration_seconds": round(duration, 3),
        "sample_rate": sr,
        "channels": channels,
        "sample_count": int(len(y)),
        "rms_energy": round(rms_overall, 4),
        "peak_amplitude": round(peak_amp, 4),
        "spectral_centroid_hz": round(centroid, 1),
        "peak_frequency_hz": round(peak_freq_hz, 1),
        "zero_crossing_rate": round(zcr, 4),
        "nyquist_hz": round(sr / 2.0, 1),
        "backend": "librosa" if librosa is not None else ("scipy" if scipy_signal is not None else "numpy"),
        "waveform": {
            "times": waveform_times,
            "min": waveform_min,
            "max": waveform_max,
            "rms": waveform_rms,
        },
        "spectrogram": {
            "rows": int(down_spec.shape[0]),
            "cols": int(down_spec.shape[1]),
            "min_db": -80.0,
            "max_db": 0.0,
            "max_freq_hz": round(float(freqs[-1]), 1) if freqs.size else round(sr / 2.0, 1),
            "duration_seconds": round(duration, 3),
            "matrix": np.round(down_spec, 1).tolist(),
        },
        "spectrum": {
            "frequencies_hz": spectrum_freqs_hz,
            "magnitude_db": spectrum_db,
        },
    }
