
import soundfile as sf
import numpy as np
from pathlib import Path

# Original MP3
source = Path(
    "staging_xc149604/"
    "XC149604-Prinia_gracilis-FL song Chhari Lake 30Jan13 LS113488.mp3"
)

# Separate test folder
output_dir = Path("staging_wav_xc149604")
output_dir.mkdir(exist_ok=True)

# Output WAV
output = output_dir / "XC149604-Delicate-Prinia.wav"

print("========== CONVERSION ==========")

# Decode actual audio samples
audio, sample_rate = sf.read(
    str(source),
    dtype="float32"
)

print("Original shape:", audio.shape)
print("Sample rate:", sample_rate)
print("Empty:", audio.size == 0)
print("All finite:", np.isfinite(audio).all())

if audio.size == 0:
    raise ValueError("Source audio is empty!")

# Write a fresh WAV file
sf.write(
    str(output),
    audio,
    sample_rate,
    format="WAV",
    subtype="PCM_16"
)

# Verify the generated WAV
info = sf.info(str(output))

print("\n========== WAV VERIFICATION ==========")
print("Output:", output)
print("Format:", info.format)
print("Sample rate:", info.samplerate)
print("Channels:", info.channels)
print("Frames:", info.frames)
print("Duration:", info.duration)
print("File size:", output.stat().st_size, "bytes")

if info.frames != audio.shape[0]:
    raise ValueError("Frame count mismatch!")

print("\nSUCCESS: WAV created and verified.")
