
import argparse
import csv
from pathlib import Path

import joblib
import numpy as np

from src.config import SAMPLE_RATE
from src.preprocessing import load_and_preprocess_audio
from src.advanced_feature_extraction import extract_advanced_features


ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "models" / "final_audio_classifier.joblib"
METADATA_DIR = ROOT / "data" / "raw"


def load_class_names():
    """Load ESC-50 numeric-label to category-name mapping."""

    metadata_files = list(METADATA_DIR.rglob("esc50.csv"))

    if not metadata_files:
        return {}

    class_names = {}

    with open(metadata_files[0], "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            class_names[int(row["target"])] = row["category"]

    return class_names


def predict_audio(audio_path):
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_FILE}")

    print("\nLoading trained model...")
    artifact = joblib.load(MODEL_FILE)
    model = artifact["model"]

    print("Preprocessing audio...")
    audio = load_and_preprocess_audio(audio_path)

    print("Extracting advanced features...")
    features = extract_advanced_features(
        audio,
        sample_rate=SAMPLE_RATE
    )

    features = np.asarray(features, dtype=np.float32).reshape(1, -1)

    if features.shape[1] != len(artifact["feature_names"]):
        raise ValueError(
            f"Expected {len(artifact['feature_names'])} features, "
            f"but extracted {features.shape[1]}."
        )

    print("Predicting sound category...")
    probabilities = model.predict_proba(features)[0]
    classes = model.named_steps["classifier"].classes_

    top_indices = np.argsort(probabilities)[::-1][:3]
    class_names = load_class_names()

    print("\n" + "=" * 45)
    print("ENVIRONMENTAL SOUND CLASSIFICATION")
    print("=" * 45)

    for rank, index in enumerate(top_indices, start=1):
        class_id = int(classes[index])
        category = class_names.get(class_id, f"Class {class_id}")
        confidence = probabilities[index] * 100

        print(
            f"{rank}. {category:<22} "
            f"Confidence: {confidence:.2f}%"
        )

    print("=" * 45)


def main():
    parser = argparse.ArgumentParser(
        description="Predict the category of an environmental audio file."
    )

    parser.add_argument(
        "audio_path",
        help="Path to the input WAV file"
    )

    args = parser.parse_args()

    try:
        predict_audio(args.audio_path)

    except Exception as error:
        print(f"\nPrediction failed: {error}")


if __name__ == "__main__":
    main()
