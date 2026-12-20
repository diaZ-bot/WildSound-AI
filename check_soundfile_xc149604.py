import soundfile as sf
from pathlib import Path

audio = Path(
    "staging_xc149604/"
    "XC149604-Prinia_gracilis-FL song Chhari Lake 30Jan13 LS113488.mp3"
)

info = sf.info(str(audio))

print("========== SOUNDFILE CHECK ==========")
print("Format:", info.format)
print("Subtype:", info.subtype)
print("Sample rate:", info.samplerate)
print("Channels:", info.channels)
print("Frames:", info.frames)
print("Duration:", info.duration)

data, sample_rate = sf.read(str(audio), dtype="float32")

print("\nDecoded shape:", data.shape)
print("Returned sample rate:", sample_rate)
print("Empty:", data.size == 0)