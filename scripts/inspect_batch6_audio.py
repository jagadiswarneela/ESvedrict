import subprocess
import re
import imageio_ffmpeg
from pathlib import Path

ff = imageio_ffmpeg.get_ffmpeg_exe()
folder = Path("data/external_audio/batch_6/originals")

for file in sorted(folder.iterdir()):
    if file.is_file():
        result = subprocess.run(
            [ff, "-i", str(file)],
            capture_output=True,
            text=True
        )
        duration = re.search(r"Duration: ([^,]+)", result.stderr)
        audio = re.search(r"Audio: ([^\n]+)", result.stderr)

        print(f"\nFile: {file.name}")
        print(f"Duration: {duration.group(1) if duration else 'Unknown'}")
        print(f"Audio: {audio.group(1).strip() if audio else 'Unknown'}")
