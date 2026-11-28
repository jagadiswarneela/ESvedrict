
import csv
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data" / "processed"
META = ROOT / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

# Load YAMNet features
X = np.load(DATA / "yamnet_features.npy")
y = np.load(DATA / "yamnet_labels.npy")
filenames = np.load(DATA / "yamnet_filenames.npy")

# Load official fold information
with open(META, "r", newline="", encoding="utf-8") as f:
    metadata = list(csv.DictReader(f))

metadata_filenames = np.array(
    [row["filename"] for row in metadata]
)

assert np.array_equal(filenames, metadata_filenames)

folds = np.array([int(row["fold"]) for row in metadata])

# Get all class names
class_names = np.unique(y)

# Define best model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000))
])

# Store predictions from all five test folds
all_predictions = np.empty_like(y, dtype=y.dtype)

print("=" * 65)
print("YAMNET BEST MODEL EVALUATION")
print("=" * 65)

print("\nModel: Logistic Regression")
print("Evaluation: Official ESC-50 5-fold protocol")

# Five-fold evaluation
for fold in range(1, 6):

    train_indices = folds != fold
    test_indices = folds == fold

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    all_predictions[test_indices] = predictions

    fold_accuracy = accuracy_score(y_test, predictions)

    print(
        f"Fold {fold}: "
        f"Accuracy = {fold_accuracy:.4f}"
    )

# Overall out-of-fold evaluation
accuracy = accuracy_score(y, all_predictions)

precision = precision_score(
    y, all_predictions, average="macro", zero_division=0
)

recall = recall_score(
    y, all_predictions, average="macro", zero_division=0
)

f1 = f1_score(
    y, all_predictions, average="macro", zero_division=0
)

print("\n" + "=" * 65)
print("OVERALL EVALUATION RESULTS")
print("=" * 65)

print(f"Accuracy:       {accuracy:.4f}")
print(f"Macro Precision:{precision:.4f}")
print(f"Macro Recall:   {recall:.4f}")
print(f"Macro F1-score: {f1:.4f}")

# Classification report
report = classification_report(
    y,
    all_predictions,
    labels=class_names,
    target_names=class_names,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

report_path = RESULTS / "yamnet_classification_report.csv"
report_df.to_csv(report_path)

print("\nClassification report:")
print(classification_report(
    y,
    all_predictions,
    labels=class_names,
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y,
    all_predictions,
    labels=class_names
)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_path = RESULTS / "yamnet_confusion_matrix.csv"
cm_df.to_csv(cm_path)

# Save predictions
predictions_df = pd.DataFrame({
    "filename": filenames,
    "actual_label": y,
    "predicted_label": all_predictions,
    "correct": y == all_predictions
})

predictions_path = RESULTS / "yamnet_predictions.csv"
predictions_df.to_csv(predictions_path, index=False)

print("\nFiles saved:")
print("Classification report:", report_path)
print("Confusion matrix:", cm_path)
print("Predictions:", predictions_path)

print("\n" + "=" * 65)
print("YAMNET EVALUATION COMPLETED!")
print("=" * 65)
