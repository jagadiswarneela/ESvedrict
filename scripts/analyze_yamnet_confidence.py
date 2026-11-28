
import csv
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data" / "processed"
META = ROOT / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv"
RESULTS = ROOT / "results"

# Load existing YAMNet features
X = np.load(DATA / "yamnet_features.npy")
y = np.load(DATA / "yamnet_labels.npy")
filenames = np.load(DATA / "yamnet_filenames.npy")

# Load official folds
with open(META, "r", newline="", encoding="utf-8") as f:
    metadata = list(csv.DictReader(f))

metadata_filenames = np.array(
    [row["filename"] for row in metadata]
)

assert np.array_equal(filenames, metadata_filenames)

folds = np.array([int(row["fold"]) for row in metadata])

class_names = np.unique(y)
class_to_index = {
    label: index for index, label in enumerate(class_names)
}

# Same Logistic Regression pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000))
])

# Store out-of-fold predictions and probabilities
all_predictions = np.empty_like(y, dtype=y.dtype)

all_probabilities = np.zeros(
    (len(y), len(class_names)),
    dtype=float
)

print("=" * 65)
print("YAMNET CONFIDENCE ANALYSIS")
print("=" * 65)

# Official five-fold evaluation
for fold in range(1, 6):

    train_indices = folds != fold
    test_indices = folds == fold

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    all_predictions[test_indices] = predictions

    classifier_classes = model.named_steps["classifier"].classes_

    for column, label in enumerate(classifier_classes):
        class_index = class_to_index[label]

        all_probabilities[test_indices, class_index] = (
            probabilities[:, column]
        )

    fold_accuracy = accuracy_score(y[test_indices], predictions)

    print(
        f"Fold {fold}: Accuracy = {fold_accuracy:.4f}"
    )

# Save complete out-of-fold probability matrix
np.save(
    RESULTS / "yamnet_oof_probabilities.npy",
    all_probabilities
)

np.save(
    RESULTS / "yamnet_class_names.npy",
    class_names
)

print("Saved complete probability matrix.")
# Get confidence of the predicted class
predicted_indices = np.argmax(all_probabilities, axis=1)

confidence = np.max(all_probabilities, axis=1)

correct = y == all_predictions

# Verify predictions and probabilities agree
assert np.array_equal(
    class_names[predicted_indices],
    all_predictions
)

# Save separate confidence report
confidence_df = pd.DataFrame({
    "filename": filenames,
    "actual_label": y,
    "predicted_label": all_predictions,
    "correct": correct,
    "confidence": confidence
})

output_path = RESULTS / "yamnet_oof_confidence.csv"

confidence_df.to_csv(output_path, index=False)

# Summary
print("\n" + "=" * 65)
print("CONFIDENCE SUMMARY")
print("=" * 65)

print(f"Total samples: {len(y)}")
print(f"Overall accuracy: {accuracy_score(y, all_predictions):.4f}")

print(
    f"Mean confidence: {confidence.mean():.4f}"
)

print(
    f"Mean confidence on correct predictions: "
    f"{confidence[correct].mean():.4f}"
)

print(
    f"Mean confidence on incorrect predictions: "
    f"{confidence[~correct].mean():.4f}"
)

print("\nSaved:", output_path)

print("\nCONFIDENCE ANALYSIS COMPLETED!")
