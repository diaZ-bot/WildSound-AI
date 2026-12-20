
from pathlib import Path
import birdnet

audio = Path(
    "staging_wav_xc149604/"
    "XC149604-Delicate-Prinia.wav"
)

def main():
    print("BirdNET version:", birdnet.__version__ if hasattr(birdnet, "__version__") else "unknown")
    print("Audio exists:", audio.exists())

    if not audio.exists():
        raise FileNotFoundError(audio)

    print("\nLoading BirdNET 3.0 model...")
    model = birdnet.load("acoustic", "3.0", "pt")

    print("Running prediction...")
    result = model.predict(str(audio))

    print("\n========== BIRDNET RESULTS ==========")
    detections = result.to_dataframe()
    print(detections.to_string(index=False))

if __name__ == "__main__":
    main()
