
from pathlib import Path
import av
import numpy as np

audio = Path(
    "staging_xc149604/"
    "XC149604-Prinia_gracilis-FL song Chhari Lake 30Jan13 LS113488.mp3"
)

print("File exists:", audio.exists())
print("File size:", audio.stat().st_size, "bytes")

try:
    container = av.open(str(audio))
    stream = container.streams.audio[0]

    print("Codec:", stream.codec_context.name)
    print("Sample rate:", stream.rate)
    print("Channels:", stream.channels)
    print("Duration:", float(stream.duration * stream.time_base)
          if stream.duration else "Unknown")

    frames = 0
    samples = []

    for frame in container.decode(stream):
        frames += 1
        samples.append(frame.to_ndarray())

    print("Decoded frames:", frames)
    print("Decoded sample arrays:", len(samples))

    if samples:
        audio_data = np.concatenate(samples, axis=-1)
        print("Decoded shape:", audio_data.shape)
        print("Minimum:", np.min(audio_data))
        print("Maximum:", np.max(audio_data))
        print("All finite:", np.isfinite(audio_data).all())

    container.close()

except Exception as e:
    print("AUDIO DIAGNOSTIC ERROR:", repr(e))
