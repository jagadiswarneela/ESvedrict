
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import N_MFCC
from src.preprocessing import load_and_preprocess_audio
from src.feature_extraction import extract_features


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "ESC-50-master"

AUDIO_DIR = DATASET_DIR / "audio"

METADATA_FILE = DATASET_DIR / "meta" / "esc50.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "esc50_features.npz"


def main():

    print("=" * 60)
    print("ESC-50 DATASET FEATURE EXTRACTION")
    print("=" * 60)

    # 1. Validate dataset paths

    if not AUDIO_DIR.is_dir():
        raise FileNotFoundError("ESC-50 audio directory not found.")

    if not METADATA_FILE.is_file():
        raise FileNotFoundError("ESC-50 metadata CSV not found.")

    # 2. Load metadata

    metadata = pd.read_csv(METADATA_FILE)

    required_columns = [
        "filename",
        "target",
        "category",
        "fold"
    ]

    if not set(required_columns).issubset(metadata.columns):
        raise ValueError("Metadata is missing required columns.")

    if metadata["filename"].duplicated().any():
        raise ValueError("Duplicate filenames found in metadata.")

    print("Total recordings:", len(metadata))
    print("Categories:", metadata["category"].nunique())
    print("Evaluation folds:", metadata["fold"].nunique())

    # 3. Extract features

    feature_rows = []

    expected_dimensions = (2 * N_MFCC) + 10

    for index, row in metadata.iterrows():

        audio_path = AUDIO_DIR / row["filename"]

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Missing audio: {row['filename']}"
            )

        audio = load_and_preprocess_audio(audio_path)

        features = extract_features(audio)

        if features.shape != (expected_dimensions,):
            raise ValueError(
                f"Unexpected feature dimensions for {row['filename']}"
            )

        feature_rows.append(features)

        # Display progress every 100 recordings

        if (index + 1) % 100 == 0 or (index + 1) == len(metadata):

            print(
                f"Processed {index + 1}/{len(metadata)} recordings"
            )

    # 4. Convert features into a NumPy matrix

    X = np.vstack(feature_rows).astype(np.float32)

    # 5. Preserve labels and predefined folds

    y = metadata["target"].to_numpy(dtype=np.int64)

    folds = metadata["fold"].to_numpy(dtype=np.int64)

    filenames = metadata["filename"].to_numpy(dtype=str)

    categories = metadata["category"].to_numpy(dtype=str)

    # 6. Validate generated feature matrix

    if X.shape != (len(metadata), expected_dimensions):
        raise ValueError("Unexpected feature matrix shape.")

    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains invalid values.")

    # 7. Generate feature names

    feature_names = (
        [f"mfcc_{i}_mean" for i in range(1, N_MFCC + 1)]
        + [f"mfcc_{i}_std" for i in range(1, N_MFCC + 1)]
        + [
            f"{name}_{stat}"
            for name in [
                "zcr",
                "spectral_centroid",
                "spectral_bandwidth",
                "spectral_rolloff",
                "rms"
            ]
            for stat in ["mean", "std"]
        ]
    )

    # 8. Save generated dataset

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_FILE,
        X=X,
        y=y,
        folds=folds,
        filenames=filenames,
        categories=categories,
        feature_names=np.asarray(feature_names, dtype=str)
    )

    # 9. Display summary

    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION COMPLETED")
    print("=" * 60)

    print("Feature matrix shape:", X.shape)
    print("Labels shape:", y.shape)
    print("Folds shape:", folds.shape)
    print("Feature dimensions:", len(feature_names))
    print("All features finite:", np.isfinite(X).all())

    print("\nSaved file:")
    print(OUTPUT_FILE)

    print("=" * 60)


if __name__ == "__main__":
    main()
