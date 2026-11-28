
import librosa
import numpy as np

from src.config import (
    SAMPLE_RATE,
    N_SAMPLES,
    N_MFCC,
    N_FFT,
    HOP_LENGTH
)


def extract_features(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """
    Extract statistical acoustic features from preprocessed audio.

    Output:
        A fixed-length feature vector of 90 values.
    """

    audio = np.asarray(audio, dtype=np.float32)

    # Validate the input audio
    if audio.ndim != 1:
        raise ValueError("Audio must be mono (one-dimensional).")

    if len(audio) != N_SAMPLES:
        raise ValueError(
            f"Expected {N_SAMPLES} samples, got {len(audio)}."
        )

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    # 1. MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    # 2. Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(
        audio,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    # 3. Spectral Centroid
    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    # 4. Spectral Bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    # 5. Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        roll_percent=0.85
    )

    # 6. RMS Energy
    rms = librosa.feature.rms(
        y=audio,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    # Calculate mean and standard deviation
    def statistics(feature):
        return [
            np.mean(feature),
            np.std(feature)
        ]

    # Combine all features in a fixed order
    feature_vector = np.concatenate([
        mfcc_mean,
        mfcc_std,
        statistics(zcr),
        statistics(centroid),
        statistics(bandwidth),
        statistics(rolloff),
        statistics(rms)
    ])

    feature_vector = feature_vector.astype(np.float32)

    if not np.isfinite(feature_vector).all():
        raise ValueError("Extracted features contain invalid values.")

    return feature_vector
