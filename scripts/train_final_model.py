
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "esc50_augmentation_ablation_features.npz"
MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "final_audio_classifier.joblib"


def main():

    print("=" * 55)
    print("FINAL AUDIO CLASSIFICATION MODEL TRAINING")
    print("=" * 55)

    # Load existing feature dataset
    data = np.load(DATA_FILE)

    X = data["X_shift"]
    y = data["y"]
    feature_names = data["feature_names"]

    print("Features:", X.shape)
    print("Labels:", y.shape)
    print("Feature count:", len(feature_names))
    print("Classes:", len(np.unique(y)))

    # Create the same model used in the experiment
    model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=3000,
                solver="lbfgs",
                random_state=42
            )
        )
    ])

    # Train using all available training examples
    print("\nTraining final model...")

    model.fit(X, y)

    # Save model and metadata together
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "classes": model.named_steps["classifier"].classes_,
        "feature_names": feature_names,
        "feature_type": "advanced_288",
        "augmentation": "time_shift",
        "sample_count": len(y)
    }

    joblib.dump(artifact, MODEL_FILE)

    print("\nTraining completed!")
    print("Saved model:", MODEL_FILE)
    print("Training samples:", len(y))
    print("Number of classes:", len(artifact["classes"]))


if __name__ == "__main__":
    main()
