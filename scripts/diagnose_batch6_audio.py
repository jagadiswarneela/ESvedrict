import subprocess
import re
import csv
import numpy as np
import imageio_ffmpeg
from pathlib import Path

folder = Path("data/external_audio/batch_6/originals")
ff = imageio_ffmpeg.get_ffmpeg_exe()
results = []

for file in sorted(folder.iterdir()):
    if not file.is_file():
        continue

    try:
        cmd = [
            ff, "-v", "error", "-i", str(file),
            "-ac", "1", "-ar", "16000",
            "-f", "f32le", "-"
        ]

        p = subprocess.run(cmd, capture_output=True, check=True)
        audio = np.frombuffer(p.stdout, dtype=np.float32)

        if len(audio) == 0:
            raise ValueError("No decoded audio")

        duration = len(audio) / 16000
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio ** 2)))
        silence = float(np.mean(np.abs(audio) < 0.005) * 100)

        if peak < 0.02 or rms < 0.005:
            status = "POOR"
        elif silence > 80 or rms < 0.02:
            status = "REVIEW"
        else:
            status = "OK"

        results.append({
            "filename": file.name,
            "duration_seconds": round(duration, 2),
            "peak": round(peak, 4),
            "rms": round(rms, 4),
            "near_silence_percent": round(silence, 2),
            "quality_flag": status
        })

    except Exception as e:
        results.append({
            "filename": file.name,
            "quality_flag": "ERROR: " + str(e)
        })

output = Path("results/batch6_audio_quality.csv")
output.parent.mkdir(exist_ok=True)

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "filename", "duration_seconds", "peak", "rms",
        "near_silence_percent", "quality_flag"
    ])
    writer.writeheader()
    writer.writerows(results)

for item in results:
    print(item)

print(f"\nSaved report: {output}")
