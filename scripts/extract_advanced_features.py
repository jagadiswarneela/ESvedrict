
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import load_and_preprocess_audio

from src.advanced_feature_extraction import (
    extract_advanced_features,
    get_advanced_feature_names
)


ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "data" / "raw" / "ESC-50-master"

AUDIO_DIR = DATASET_DIR / "audio"

METADATA_FILE = DATASET_DIR / "meta" / "esc50.csv"

OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "esc50_advanced_features.npz"


def main():

    print("=" * 60)
    print("ADVANCED ESC-50 FEATURE EXTRACTION")
    print("=" * 60)

    metadata = pd.read_csv(METADATA_FILE)

    if len(metadata) != 2000:
        raise ValueError("Expected 2000 metadata records.")

    feature_names = get_advanced_feature_names()

    if len(feature_names) != 288:
        raise ValueError("Expected 288 feature names.")

    feature_rows = []

    for index, row in metadata.iterrows():

        audio_path = AUDIO_DIR / row["filename"]

        if not audio_path.is_file():
            raise FileNotFoundError(str(audio_path))

        audio = load_and_preprocess_audio(audio_path)

        features = extract_advanced_features(audio)

        feature_rows.append(features)

        if (index + 1) % 100 == 0:

            print(
                f"Processed {index + 1}/2000 recordings"
            )

    X = np.vstack(feature_rows).astype(np.float32)

    y = metadata["target"].to_numpy(dtype=np.int64)

    folds = metadata["fold"].to_numpy(dtype=np.int64)

    filenames = metadata["filename"].to_numpy(dtype=str)

    categories = metadata["category"].to_numpy(dtype=str)

    if X.shape != (2000, 288):
        raise ValueError(f"Unexpected feature shape: {X.shape}")

    if not np.isfinite(X).all():
        raise ValueError("Invalid values found in feature matrix.")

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

    print("\n" + "=" * 60)
    print("ADVANCED FEATURE EXTRACTION COMPLETED")
    print("=" * 60)

    print("Feature matrix:", X.shape)
    print("Labels:", y.shape)
    print("Folds:", folds.shape)
    print("Feature dimensions:", len(feature_names))
    print("All values finite:", np.isfinite(X).all())
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

