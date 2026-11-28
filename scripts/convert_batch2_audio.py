
from pathlib import Path
import subprocess
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "external_audio" / "batch_2" / "wav"
OUTPUT_DIR = ROOT / "data" / "external_audio" / "batch_2" / "converted"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

supported_formats = [".ogg", ".oga", ".flac"]

success = 0
failed = 0

for audio_path in sorted(INPUT_DIR.iterdir()):

    if not audio_path.is_file():
        continue

    if audio_path.suffix.lower() not in supported_formats:
        continue

    output_path = OUTPUT_DIR / (audio_path.stem + ".wav")

    print(f"\nConverting: {audio_path.name}")

    try:
        subprocess.run(
            [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel", "error",
                "-y",
                "-i", str(audio_path),
                "-vn",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "pcm_s16le",
                str(output_path)
            ],
            check=True
        )

        print(f"SUCCESS: {output_path.name}")
        success += 1

    except subprocess.CalledProcessError as error:
        print(f"FAILED: {audio_path.name}")
        print(error)
        failed += 1

print("\n" + "=" * 45)
print("BATCH 2 CONVERSION SUMMARY")
print("=" * 45)
print("Successful:", success)
print("Failed:", failed)
print("Output folder:", OUTPUT_DIR)
