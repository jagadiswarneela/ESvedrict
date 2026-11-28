from pathlib import Path

import librosa
import numpy as np

from src.config import (
    SAMPLE_RATE,
    DURATION_SECONDS,
    N_SAMPLES
)


class AudioPreprocessingError(Exception):
    """Raised when audio preprocessing fails."""
    pass


def load_and_preprocess_audio(
    audio_path: str | Path,
    sample_rate: int = SAMPLE_RATE,
    duration: float = DURATION_SECONDS
) -> np.ndarray:

    """
    Load and preprocess an environmental audio recording.

    Operations:
    1. Validate the audio file.
    2. Convert audio to mono.
    3. Resample to the required sampling rate.
    4. Convert audio into a fixed-duration window.
    5. Return a float32 NumPy array.
    """

    path = Path(audio_path)

    # 1. Validate file existence

    if not path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {path.name}"
        )

    if not path.is_file():
        raise AudioPreprocessingError(
            "The provided path is not a file."
        )

    # WAV is our initially supported format.

    if path.suffix.lower() != ".wav":
        raise AudioPreprocessingError(
            "Currently, only WAV files are supported."
        )

    # 2. Validate configuration

    if sample_rate <= 0 or duration <= 0:
        raise ValueError(
            "Sample rate and duration must be positive."
        )

    target_samples = round(sample_rate * duration)

    # 3. Load audio, convert to mono and resample

    try:

        audio, _ = librosa.load(
            path,
            sr=sample_rate,
            mono=True
        )

    except Exception as exc:

        raise AudioPreprocessingError(
            f"Unable to decode audio file: {path.name}"
        ) from exc

    # 4. Convert to float32

    audio = np.asarray(audio, dtype=np.float32)

    # 5. Check for empty audio

    if audio.size == 0:
        raise AudioPreprocessingError(
            "The audio recording is empty."
        )

    # 6. Check for invalid numerical values

    if not np.isfinite(audio).all():
        raise AudioPreprocessingError(
            "Audio contains invalid numerical values."
        )

    # 7. Crop or pad to exactly five seconds

    if len(audio) > target_samples:

        audio = audio[:target_samples]

    elif len(audio) < target_samples:

        padding = target_samples - len(audio)

        audio = np.pad(
            audio,
            (0, padding),
            mode="constant"
        )

    # 8. Return processed audio

    return np.asarray(audio, dtype=np.float32)