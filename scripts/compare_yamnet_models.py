
import csv
import time
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
META = ROOT / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

# Load YAMNet embeddings and labels
X = np.load(DATA / "yamnet_features.npy")
y = np.load(DATA / "yamnet_labels.npy")
filenames = np.load(DATA / "yamnet_filenames.npy")

# Load official ESC-50 fold information
with open(META, "r", newline="", encoding="utf-8") as f:
    metadata = list(csv.DictReader(f))

metadata_filenames = np.array(
    [row["filename"] for row in metadata]
)

assert np.array_equal(filenames, metadata_filenames), (
    "Filename order does not match metadata!"
)

folds = np.array([int(row["fold"]) for row in metadata])

# Define classifiers
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=5000))
    ]),

    "RBF SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(kernel="rbf"))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
}

print("=" * 65)
print("YAMNET CLASSIFIER COMPARISON")
print("=" * 65)

print("\nFeature shape:", X.shape)
print("Total samples:", len(y))
print("Number of classes:", len(np.unique(y)))
print("Evaluation: Official ESC-50 5-fold protocol")

all_results = []

for model_name, model in models.items():

    print("\n" + "-" * 65)
    print("Model:", model_name)
    print("-" * 65)

    fold_accuracies = []
    fold_precisions = []
    fold_recalls = []
    fold_f1_scores = []

    total_fit_time = 0
    total_predict_time = 0

    for fold in range(1, 6):

        train_indices = folds != fold
        test_indices = folds == fold

        X_train, X_test = X[train_indices], X[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]

        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - start

        start = time.perf_counter()
        predictions = model.predict(X_test)
        predict_time = time.perf_counter() - start

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, average="macro", zero_division=0
        )
        recall = recall_score(
            y_test, predictions, average="macro", zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, average="macro", zero_division=0
        )

        fold_accuracies.append(accuracy)
        fold_precisions.append(precision)
        fold_recalls.append(recall)
        fold_f1_scores.append(f1)

        total_fit_time += fit_time
        total_predict_time += predict_time

        print(
            f"Fold {fold}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro-F1={f1:.4f}"
        )

    result = {
        "Model": model_name,
        "Accuracy Mean": np.mean(fold_accuracies),
        "Accuracy Std": np.std(fold_accuracies),
        "Macro Precision Mean": np.mean(fold_precisions),
        "Macro Recall Mean": np.mean(fold_recalls),
        "Macro F1 Mean": np.mean(fold_f1_scores),
        "Macro F1 Std": np.std(fold_f1_scores),
        "Fit Time Total": total_fit_time,
        "Predict Time Total": total_predict_time
    }

    all_results.append(result)

    print("\nAverage Accuracy:", f"{result['Accuracy Mean']:.4f}")
    print("Average Macro-F1:", f"{result['Macro F1 Mean']:.4f}")

# Create and display comparison table
results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by="Accuracy Mean",
    ascending=False
)

output_path = RESULTS / "yamnet_model_comparison.csv"
results_df.to_csv(output_path, index=False)

print("\n" + "=" * 65)
print("FINAL YAMNET MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nResults saved to:", output_path)
print("\nYAMNET MODEL COMPARISON COMPLETED!")
