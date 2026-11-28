
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.model_training import build_models


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    PROJECT_ROOT / "data" / "processed" / "esc50_features.npz"
)

REPORT_DIR = PROJECT_ROOT / "reports"

EXPECTED_SAMPLES = 2000
EXPECTED_FEATURES = 90
EXPECTED_CLASSES = 50
EXPECTED_FOLDS = [1, 2, 3, 4, 5]


# --------------------------------------------------
# 2. LOAD AND VALIDATE THE FEATURE DATASET
# --------------------------------------------------

def load_feature_dataset():

    if not FEATURE_FILE.is_file():
        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURE_FILE}"
        )

    with np.load(FEATURE_FILE, allow_pickle=False) as data:

        required_keys = {
            "X",
            "y",
            "folds",
            "filenames",
            "categories",
            "feature_names"
        }

        if not required_keys.issubset(data.files):
            raise ValueError("Feature file is missing required arrays.")

        X = data["X"]
        y = data["y"]
        folds = data["folds"]
        filenames = data["filenames"]
        categories = data["categories"]
        feature_names = data["feature_names"]

    # Check dimensions

    if X.shape != (EXPECTED_SAMPLES, EXPECTED_FEATURES):
        raise ValueError(f"Unexpected feature matrix shape: {X.shape}")

    if not all(
        len(array) == EXPECTED_SAMPLES
        for array in [y, folds, filenames, categories]
    ):
        raise ValueError("Dataset arrays have inconsistent lengths.")

    if len(feature_names) != EXPECTED_FEATURES:
        raise ValueError("Unexpected number of feature names.")

    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains invalid values.")

    # Check classes

    class_ids, class_counts = np.unique(
        y, return_counts=True
    )

    if len(class_ids) != EXPECTED_CLASSES:
        raise ValueError("Expected exactly 50 sound categories.")

    if not np.all(class_counts == 40):
        raise ValueError("Every category must have 40 samples.")

    # Check predefined folds

    fold_ids, fold_counts = np.unique(
        folds, return_counts=True
    )

    if fold_ids.tolist() != EXPECTED_FOLDS:
        raise ValueError("Unexpected evaluation folds.")

    if not np.all(fold_counts == 400):
        raise ValueError("Every evaluation fold must have 400 samples.")

    if len(np.unique(filenames)) != EXPECTED_SAMPLES:
        raise ValueError("Duplicate filenames found.")

    # Build a reliable class ID to category mapping

    class_mapping = {}

    for class_id, category in zip(y, categories):

        class_id = int(class_id)
        category = str(category)

        if (
            class_id in class_mapping
            and class_mapping[class_id] != category
        ):
            raise ValueError("Inconsistent class-label mapping.")

        class_mapping[class_id] = category

    if len(set(class_mapping.values())) != EXPECTED_CLASSES:
        raise ValueError("Category mapping is not one-to-one.")

    return (
        X,
        y,
        folds,
        filenames,
        categories,
        class_mapping,
        class_ids
    )


# --------------------------------------------------
# 3. EVALUATE ONE MODEL USING FIVE PREDEFINED FOLDS
# --------------------------------------------------

def evaluate_model(
    model_name,
    base_model,
    X,
    y,
    folds
):

    fold_results = []

    oof_predictions = np.full(
        len(y), -1, dtype=np.int64
    )

    assigned = np.zeros(len(y), dtype=bool)

    for test_fold in EXPECTED_FOLDS:

        train_indices = np.where(folds != test_fold)[0]
        test_indices = np.where(folds == test_fold)[0]

        X_train = X[train_indices]
        y_train = y[train_indices]

        X_test = X[test_indices]
        y_test = y[test_indices]

        # Create a fresh model for each fold

        model = clone(base_model)

        # Train

        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        fit_seconds = time.perf_counter() - start_time

        # Predict

        start_time = time.perf_counter()

        predictions = model.predict(X_test)

        predict_seconds = time.perf_counter() - start_time

        # Store out-of-fold predictions

        if assigned[test_indices].any():
            raise ValueError("A sample has been tested more than once.")

        oof_predictions[test_indices] = predictions
        assigned[test_indices] = True

        # Calculate metrics

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        result = {
            "model": model_name,
            "fold": int(test_fold),
            "accuracy": float(accuracy),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(macro_f1),
            "fit_seconds": float(fit_seconds),
            "predict_seconds": float(predict_seconds)
        }

        fold_results.append(result)

        print(
            f"Fold {test_fold}/5 | "
            f"Accuracy: {accuracy:.4f} | "
            f"Macro-F1: {macro_f1:.4f} | "
            f"Training: {fit_seconds:.2f}s"
        )

    if not assigned.all():
        raise ValueError("Some recordings were not evaluated.")

    return fold_results, oof_predictions


# --------------------------------------------------
# 4. GENERATE EVALUATION REPORTS
# --------------------------------------------------

def generate_reports(
    fold_df,
    summary_df,
    predictions_by_model,
    y,
    folds,
    filenames,
    categories,
    class_mapping,
    class_ids
):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save fold-wise results

    fold_df.to_csv(
        REPORT_DIR / "fold_metrics.csv",
        index=False
    )

    # Save model comparison

    summary_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    # Save all out-of-fold predictions

    prediction_frames = []

    for model_name, predictions in predictions_by_model.items():

        frame = pd.DataFrame({
            "model": model_name,
            "filename": filenames,
            "fold": folds,
            "true_label": y,
            "true_category": categories,
            "predicted_label": predictions,
            "correct": predictions == y
        })

        frame["predicted_category"] = [
            class_mapping[int(label)]
            for label in predictions
        ]

        prediction_frames.append(frame)

    all_predictions = pd.concat(
        prediction_frames,
        ignore_index=True
    )

    all_predictions.to_csv(
        REPORT_DIR / "oof_predictions.csv",
        index=False
    )

    # Select the model with the best mean macro-F1

    ranked = summary_df.sort_values(
        by=["macro_f1_mean", "accuracy_mean"],
        ascending=False
    )

    best_model_name = str(ranked.iloc[0]["model"])

    best_predictions = predictions_by_model[best_model_name]

    # Generate per-class report from out-of-fold predictions

    class_names = [
        class_mapping[int(class_id)]
        for class_id in class_ids
    ]

    report = classification_report(
        y,
        best_predictions,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    safe_name = (
        best_model_name.lower()
        .replace(" ", "_")
    )

    report_df.to_csv(
        REPORT_DIR / f"classification_report_{safe_name}.csv"
    )

    # Generate confusion matrix

    cm = confusion_matrix(
        y,
        best_predictions,
        labels=class_ids
    )

    cm_df = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    )

    cm_df.index.name = "Actual"
    cm_df.columns.name = "Predicted"

    cm_df.to_csv(
        REPORT_DIR / f"confusion_matrix_{safe_name}.csv"
    )

    # Model comparison chart

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        summary_df["model"],
        summary_df["macro_f1_mean"],
        yerr=summary_df["macro_f1_std"],
        capsize=5
    )

    ax.set_title("Model Comparison — Mean Macro-F1")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / "model_comparison.png",
        dpi=160
    )

    plt.close(fig)

    # Fold-wise Macro-F1 chart

    fig, ax = plt.subplots(figsize=(9, 6))

    for model_name, group in fold_df.groupby("model", sort=False):

        group = group.sort_values("fold")

        ax.plot(
            group["fold"],
            group["macro_f1"],
            marker="o",
            label=model_name
        )

    ax.set_title("Fold-wise Macro-F1 Comparison")
    ax.set_xlabel("Evaluation Fold")
    ax.set_ylabel("Macro-F1")
    ax.set_xticks(EXPECTED_FOLDS)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / "fold_wise_macro_f1.png",
        dpi=160
    )

    plt.close(fig)

    # Per-class F1 chart for the selected model

    class_report = report_df.loc[class_names]

    fig, ax = plt.subplots(figsize=(16, 7))

    ax.bar(
        class_names,
        class_report["f1-score"]
    )

    ax.set_title(f"Per-Class F1 — {best_model_name}")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=90)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / f"per_class_f1_{safe_name}.png",
        dpi=160
    )

    plt.close(fig)

    # Confusion matrix chart

    fig, ax = plt.subplots(figsize=(18, 16))

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    fig.colorbar(image, ax=ax)

    ax.set_title(f"Confusion Matrix — {best_model_name}")
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))

    ax.set_xticklabels(
        class_names,
        rotation=90,
        fontsize=6
    )

    ax.set_yticklabels(
        class_names,
        fontsize=6
    )

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / f"confusion_matrix_{safe_name}.png",
        dpi=160
    )

    plt.close(fig)

    # Save overall experiment information

    metrics = {
        "evaluation": "Five predefined ESC-50 folds",
        "samples": int(len(y)),
        "features_per_sample": int(90),
        "classes": int(len(class_ids)),
        "best_model_by_mean_macro_f1": best_model_name,
        "model_comparison": summary_df.to_dict(orient="records")
    }

    with open(
        REPORT_DIR / "model_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    return best_model_name


# --------------------------------------------------
# 5. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("ESC-50 MACHINE LEARNING EVALUATION")
    print("=" * 60)

    # Load and validate saved features

    (
        X,
        y,
        folds,
        filenames,
        categories,
        class_mapping,
        class_ids
    ) = load_feature_dataset()

    print("Feature matrix:", X.shape)
    print("Categories:", len(class_ids))
    print("Folds:", sorted(np.unique(folds).tolist()))

    # Create the three classifiers

    models = build_models()

    all_fold_results = []
    predictions_by_model = {}

    # Evaluate all models

    for model_index, (model_name, base_model) in enumerate(
        models.items(), start=1
    ):

        print("\n" + "=" * 60)
        print(f"MODEL {model_index}/3: {model_name}")
        print("=" * 60)

        fold_results, predictions = evaluate_model(
            model_name,
            base_model,
            X,
            y,
            folds
        )

        all_fold_results.extend(fold_results)

        predictions_by_model[model_name] = predictions

    # Combine fold results

    fold_df = pd.DataFrame(all_fold_results)

    # Calculate mean and standard deviation

    metric_columns = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "fit_seconds",
        "predict_seconds"
    ]

    summary_rows = []

    for model_name, group in fold_df.groupby("model", sort=False):

        row = {"model": model_name}

        for metric in metric_columns:

            row[f"{metric}_mean"] = float(group[metric].mean())

            row[f"{metric}_std"] = float(
                group[metric].std(ddof=1)
            )

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    # Generate saved reports and charts

    best_model_name = generate_reports(
        fold_df,
        summary_df,
        predictions_by_model,
        y,
        folds,
        filenames,
        categories,
        class_mapping,
        class_ids
    )

    # Display actual results

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    columns_to_display = [
        "model",
        "accuracy_mean",
        "macro_f1_mean",
        "macro_f1_std",
        "fit_seconds_mean"
    ]

    print(
        summary_df[columns_to_display].to_string(index=False)
    )

    print("\nSelected model:", best_model_name)

    print("\nEvaluation files saved in:")
    print(REPORT_DIR)

    print("\nMODEL EVALUATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
