from pathlib import Path
import subprocess
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "external_audio" / "batch_3" / "wav"
OUTPUT_DIR = ROOT / "data" / "external_audio" / "batch_3" / "converted"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

for audio in INPUT_DIR.glob("*.ogg"):
    output = OUTPUT_DIR / "Chinook_helicopter.wav"

    subprocess.run([
        ffmpeg, "-y", "-i", str(audio),
        "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(output)
    ], check=True)

    print("Converted:", output)

print("BATCH 3 CONVERSION COMPLETED!")