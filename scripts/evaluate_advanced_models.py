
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
    classification_report,
    confusion_matrix
)

from src.model_training import build_models


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    ROOT / "data" / "processed"
    / "esc50_advanced_features.npz"
)

# Keep advanced results separate from baseline results

REPORT_DIR = ROOT / "reports" / "advanced_features"

EXPECTED_FOLDS = [1, 2, 3, 4, 5]


# --------------------------------------------------
# LOAD AND VALIDATE DATASET
# --------------------------------------------------

def load_dataset():

    if not FEATURE_FILE.is_file():
        raise FileNotFoundError(
            f"Advanced feature file not found: {FEATURE_FILE}"
        )

    with np.load(FEATURE_FILE, allow_pickle=False) as data:

        X = data["X"]
        y = data["y"]
        folds = data["folds"]
        filenames = data["filenames"]
        categories = data["categories"]
        feature_names = data["feature_names"]

    if X.shape != (2000, 288):
        raise ValueError(
            f"Expected (2000, 288), received {X.shape}"
        )

    if not all(
        len(a) == 2000
        for a in [y, folds, filenames, categories]
    ):
        raise ValueError("Dataset arrays have inconsistent lengths.")

    if len(feature_names) != 288:
        raise ValueError("Expected 288 feature names.")

    if not np.isfinite(X).all():
        raise ValueError("Invalid feature values detected.")

    if len(np.unique(y)) != 50:
        raise ValueError("Expected 50 classes.")

    if len(np.unique(filenames)) != 2000:
        raise ValueError("Duplicate filenames detected.")

    fold_ids, fold_counts = np.unique(folds, return_counts=True)

    if fold_ids.tolist() != EXPECTED_FOLDS:
        raise ValueError("Incorrect fold IDs.")

    if not np.all(fold_counts == 400):
        raise ValueError("Incorrect fold distribution.")

    class_mapping = {}

    for label, category in zip(y, categories):

        key = int(label)
        value = str(category)

        if key in class_mapping and class_mapping[key] != value:
            raise ValueError("Inconsistent category mapping.")

        class_mapping[key] = value

    if len(set(class_mapping.values())) != 50:
        raise ValueError("Invalid category mapping.")

    return X, y, folds, filenames, categories, class_mapping


# --------------------------------------------------
# FIVE-FOLD MODEL EVALUATION
# --------------------------------------------------

def evaluate_model(model_name, base_model, X, y, folds):

    results = []

    predictions = np.full(len(y), -1, dtype=np.int64)

    tested = np.zeros(len(y), dtype=bool)

    for test_fold in EXPECTED_FOLDS:

        train_idx = np.where(folds != test_fold)[0]
        test_idx = np.where(folds == test_fold)[0]

        model = clone(base_model)

        # Train only on four folds

        start = time.perf_counter()

        model.fit(X[train_idx], y[train_idx])

        fit_time = time.perf_counter() - start

        # Predict the untouched test fold

        start = time.perf_counter()

        fold_predictions = model.predict(X[test_idx])

        predict_time = time.perf_counter() - start

        if tested[test_idx].any():
            raise ValueError("Test samples overlap between folds.")

        predictions[test_idx] = fold_predictions

        tested[test_idx] = True

        # Calculate actual test metrics

        accuracy = accuracy_score(
            y[test_idx], fold_predictions
        )

        precision = precision_score(
            y[test_idx],
            fold_predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y[test_idx],
            fold_predictions,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            y[test_idx],
            fold_predictions,
            average="macro",
            zero_division=0
        )

        results.append({
            "model": model_name,
            "fold": int(test_fold),
            "accuracy": float(accuracy),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(macro_f1),
            "fit_seconds": float(fit_time),
            "predict_seconds": float(predict_time)
        })

        print(
            f"Fold {test_fold}/5 | "
            f"Accuracy: {accuracy:.4f} | "
            f"Macro-F1: {macro_f1:.4f} | "
            f"Training: {fit_time:.2f}s"
        )

    if not tested.all():
        raise ValueError("Not every recording was tested.")

    if np.any(predictions < 0):
        raise ValueError("Missing out-of-fold predictions.")

    return results, predictions


# --------------------------------------------------
# SAVE REPORTS AND VISUALIZATIONS
# --------------------------------------------------

def save_reports(
    fold_df,
    summary_df,
    predictions_by_model,
    y,
    folds,
    filenames,
    categories,
    class_mapping
):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Fold-wise metrics

    fold_df.to_csv(
        REPORT_DIR / "fold_metrics.csv",
        index=False
    )

    # Model comparison

    summary_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    # Out-of-fold predictions

    frames = []

    for model_name, pred in predictions_by_model.items():

        frame = pd.DataFrame({
            "model": model_name,
            "filename": filenames,
            "fold": folds,
            "true_label": y,
            "true_category": categories,
            "predicted_label": pred,
            "predicted_category": [
                class_mapping[int(value)] for value in pred
            ],
            "correct": pred == y
        })

        frames.append(frame)

    pd.concat(
        frames,
        ignore_index=True
    ).to_csv(
        REPORT_DIR / "oof_predictions.csv",
        index=False
    )

    # Select by mean fold macro-F1

    ranking = summary_df.sort_values(
        ["macro_f1_mean", "accuracy_mean"],
        ascending=False
    )

    best_name = str(ranking.iloc[0]["model"])

    best_predictions = predictions_by_model[best_name]

    class_ids = sorted(class_mapping.keys())

    class_names = [
        class_mapping[i] for i in class_ids
    ]

    # Per-class classification report

    report = classification_report(
        y,
        best_predictions,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        REPORT_DIR / "classification_report.csv"
    )

    # Confusion matrix

    cm = confusion_matrix(
        y,
        best_predictions,
        labels=class_ids
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        REPORT_DIR / "confusion_matrix.csv"
    )

    # Model comparison chart

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        summary_df["model"],
        summary_df["macro_f1_mean"],
        yerr=summary_df["macro_f1_std"],
        capsize=5
    )

    ax.set_title("Advanced Features: Model Comparison")
    ax.set_ylabel("Mean Macro-F1")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "model_comparison.png",
        dpi=160
    )

    plt.close()

    # Fold-wise comparison chart

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, group in fold_df.groupby("model", sort=False):

        group = group.sort_values("fold")

        ax.plot(
            group["fold"],
            group["macro_f1"],
            marker="o",
            label=name
        )

    ax.set_title("Advanced Features: Fold-wise Macro-F1")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Macro-F1")
    ax.set_xticks(EXPECTED_FOLDS)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "fold_wise_macro_f1.png",
        dpi=160
    )

    plt.close()

    # Save experiment metrics

    metrics = {
        "feature_set": "Advanced acoustic features",
        "feature_dimensions": 288,
        "samples": 2000,
        "evaluation": "Five predefined ESC-50 folds",
        "best_model_by_mean_macro_f1": best_name,
        "model_comparison": summary_df.to_dict(
            orient="records"
        )
    }

    with open(
        REPORT_DIR / "model_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    return best_name


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("ADVANCED FEATURE MODEL EVALUATION")
    print("=" * 60)

    X, y, folds, filenames, categories, class_mapping = (
        load_dataset()
    )

    print("Feature matrix:", X.shape)
    print("Classes:", len(class_mapping))
    print("Folds:", EXPECTED_FOLDS)

    models = build_models()

    all_results = []

    predictions_by_model = {}

    for index, (name, model) in enumerate(
        models.items(), start=1
    ):

        print("\n" + "=" * 60)
        print(f"MODEL {index}/3: {name}")
        print("=" * 60)

        results, predictions = evaluate_model(
            name, model, X, y, folds
        )

        all_results.extend(results)

        predictions_by_model[name] = predictions

    fold_df = pd.DataFrame(all_results)

    metric_names = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "fit_seconds",
        "predict_seconds"
    ]

    summary_rows = []

    for name, group in fold_df.groupby("model", sort=False):

        row = {"model": name}

        for metric in metric_names:

            row[f"{metric}_mean"] = float(
                group[metric].mean()
            )

            row[f"{metric}_std"] = float(
                group[metric].std(ddof=1)
            )

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    best_name = save_reports(
        fold_df,
        summary_df,
        predictions_by_model,
        y,
        folds,
        filenames,
        categories,
        class_mapping
    )

    print("\n" + "=" * 60)
    print("ADVANCED FEATURE MODEL COMPARISON")
    print("=" * 60)

    print(
        summary_df[
            [
                "model",
                "accuracy_mean",
                "macro_f1_mean",
                "macro_f1_std"
            ]
        ].to_string(index=False)
    )

    print("\nBest advanced-feature model:", best_name)

    print("\nReports saved to:", REPORT_DIR)

    print("ADVANCED EVALUATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
