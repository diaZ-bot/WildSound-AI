
import soundfile as sf
from pathlib import Path

audio = next(Path("staging_xc149604").glob("XC149604-*.mp3"))

with sf.SoundFile(str(audio)) as f:
    print("========== AUDIO INFORMATION ==========")
    print("Frames:", f.frames)
    print("Sample rate:", f.samplerate)

    segment_duration = 3
    segment_frames = segment_duration * f.samplerate

    total_segments = (
        f.frames + segment_frames - 1
    ) // segment_frames

    print("Expected segments:", total_segments)

    print("\n========== SEGMENT TEST ==========")

    for i in range(total_segments):
        start = i * segment_frames
        end = min(start + segment_frames, f.frames)

        f.seek(start)
        data = f.read(end - start, dtype="float32")

        mono = (
            data.mean(axis=1)
            if data.ndim == 2
            else data
        )

        print(
            f"Segment {i + 1}:",
            "start =", start,
            "end =", end,
            "shape =", data.shape,
            "mono samples =", len(mono),
            "empty =", mono.size == 0
        )

print("\n========== TEST COMPLETED ==========")
