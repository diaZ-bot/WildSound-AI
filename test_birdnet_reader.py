
import soundfile as sf
import numpy as np
from pathlib import Path

# Locate XC149604 audio
audio = Path(
    "staging_xc149604/"
    "XC149604-Prinia_gracilis-FL song Chhari Lake 30Jan13 LS113488.mp3"
)

print("========== FILE CHECK ==========")
print("File:", audio)
print("Exists:", audio.exists())

if not audio.exists():
    raise FileNotFoundError("XC149604 audio file not found!")

# Open audio using SoundFile
with sf.SoundFile(str(audio)) as f:

    print("\n========== SOUNDFILE INFORMATION ==========")
    print("Format:", f.format)
    print("Subtype:", f.subtype)
    print("Sample rate:", f.samplerate)
    print("Channels:", f.channels)
    print("Frames:", f.frames)
    print("Duration:", f.frames / f.samplerate, "seconds")

    # Read first 3 seconds
    first_samples = min(3 * f.samplerate, f.frames)

    data = f.read(
        first_samples,
        dtype="float32"
    )

    print("\n========== FIRST 3 SECONDS ==========")
    print("Decoded shape:", data.shape)
    print("Empty:", data.size == 0)
    print("All finite:", np.isfinite(data).all())

    # Read remaining audio
    remaining = f.read(dtype="float32")

    print("\n========== REMAINING AUDIO ==========")
    print("Decoded shape:", remaining.shape)
    print("Empty:", remaining.size == 0)
    print("All finite:", np.isfinite(remaining).all())

print("\n========== TEST COMPLETED ==========")
