
import librosa
import numpy as np

from src.config import (
    SAMPLE_RATE,
    N_SAMPLES,
    N_MFCC,
    N_FFT,
    HOP_LENGTH
)


def summarize(feature):
    """Return mean and standard deviation for each feature row."""

    return np.concatenate([
        np.mean(feature, axis=1),
        np.std(feature, axis=1)
    ])


def get_advanced_feature_names():
    """Return feature names in exactly the extraction order."""

    names = []

    for prefix in ["mfcc", "mfcc_delta", "mfcc_delta2"]:
        names.extend(
            [f"{prefix}_{i}_mean" for i in range(1, N_MFCC + 1)]
        )
        names.extend(
            [f"{prefix}_{i}_std" for i in range(1, N_MFCC + 1)]
        )

    names.extend([
        f"spectral_contrast_band_{i}_mean"
        for i in range(1, 8)
    ])

    names.extend([
        f"spectral_contrast_band_{i}_std"
        for i in range(1, 8)
    ])

    names.extend([
        f"chroma_{i}_mean" for i in range(12)
    ])

    names.extend([
        f"chroma_{i}_std" for i in range(12)
    ])

    for feature in [
        "zcr",
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_rolloff",
        "rms"
    ]:
        names.extend([
            f"{feature}_mean",
            f"{feature}_std"
        ])

    return names


def extract_advanced_features(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """
    Extract an expanded 288-dimensional acoustic feature vector.
    """

    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim != 1:
        raise ValueError("Audio must be mono.")

    if len(audio) != N_SAMPLES:
        raise ValueError(
            f"Expected {N_SAMPLES} samples, received {len(audio)}."
        )

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    # 1. Static MFCC features

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    # 2. First-order MFCC derivatives

    mfcc_delta = librosa.feature.delta(
        mfcc,
        order=1
    )

    # 3. Second-order MFCC derivatives

    mfcc_delta2 = librosa.feature.delta(
        mfcc,
        order=2
    )

    # 4. Spectral contrast
    # Six frequency bands produce seven contrast rows.

    contrast = librosa.feature.spectral_contrast(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_bands=6,
        fmin=80.0
    )

    # 5. Chroma STFT

    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_chroma=12
    )

    # 6. Additional acoustic features

    zcr = librosa.feature.zero_crossing_rate(
        audio,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    rolloff = librosa.feature.spectral_rolloff(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        roll_percent=0.85
    )

    rms = librosa.feature.rms(
        y=audio,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    # 7. Combine all feature summaries in a fixed order

    feature_vector = np.concatenate([

        summarize(mfcc),

        summarize(mfcc_delta),

        summarize(mfcc_delta2),

        summarize(contrast),

        summarize(chroma),

        np.array([
            np.mean(zcr), np.std(zcr),
            np.mean(centroid), np.std(centroid),
            np.mean(bandwidth), np.std(bandwidth),
            np.mean(rolloff), np.std(rolloff),
            np.mean(rms), np.std(rms)
        ])

    ]).astype(np.float32)

    if feature_vector.shape != (288,):
        raise ValueError(
            f"Expected 288 features, received {feature_vector.shape}."
        )

    if not np.isfinite(feature_vector).all():
        raise ValueError("Extracted features contain invalid values.")

    return feature_vector
