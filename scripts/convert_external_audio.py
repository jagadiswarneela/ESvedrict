
from pathlib import Path
import librosa
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "external_audio"
OUTPUT_DIR = INPUT_DIR / "wav"

OUTPUT_DIR.mkdir(exist_ok=True)

for audio_path in INPUT_DIR.iterdir():

    if not audio_path.is_file():
        continue

    if audio_path.suffix.lower() not in [".flac", ".ogg"]:
        continue

    print("Converting:", audio_path.name)

    waveform, sr = librosa.load(
        audio_path,
        sr=16000,
        mono=True
    )

    output_path = OUTPUT_DIR / (
        audio_path.stem + ".wav"
    )

    sf.write(output_path, waveform, 16000)

    print("Saved:", output_path.name)

print("\nCONVERSION COMPLETED!")
