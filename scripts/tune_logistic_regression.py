
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    ROOT / "data" / "processed"
    / "esc50_advanced_features.npz"
)

REPORT_DIR = ROOT / "reports" / "hyperparameter_tuning"

EXPECTED_FOLDS = [1, 2, 3, 4, 5]

C_VALUES = [0.001, 0.01, 0.1, 1, 10, 100]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_dataset():

    if not FEATURE_FILE.is_file():
        raise FileNotFoundError(
            "Advanced feature dataset not found."
        )

    with np.load(FEATURE_FILE, allow_pickle=False) as data:

        X = data["X"]
        y = data["y"]
        folds = data["folds"]
        filenames = data["filenames"]

    if X.shape != (2000, 288):
        raise ValueError(f"Unexpected feature shape: {X.shape}")

    if not np.isfinite(X).all():
        raise ValueError("Invalid numerical features.")

    if len(np.unique(y)) != 50:
        raise ValueError("Expected 50 classes.")

    if np.unique(folds).tolist() != EXPECTED_FOLDS:
        raise ValueError("Unexpected evaluation folds.")

    if len(np.unique(filenames)) != 2000:
        raise ValueError("Duplicate recording filenames.")

    # Retrieve original Freesound source IDs

    metadata_file = (
        ROOT / "data" / "raw" /
        "ESC-50-master" / "meta" / "esc50.csv"
    )

    metadata = pd.read_csv(metadata_file)

    source_lookup = metadata.set_index(
        "filename"
    )["src_file"]

    groups = pd.Series(filenames).map(source_lookup)

    if groups.isna().any():
        raise ValueError(
            "Some source IDs could not be matched."
        )

    return X, y, folds, filenames, groups.to_numpy()


# --------------------------------------------------
# MODEL AND PARAMETER GRID
# --------------------------------------------------

def create_search():

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=5000,
                solver="lbfgs",
                random_state=42
            )
        )
    ])

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "classifier__C": C_VALUES
        },
        scoring="f1_macro",
        cv=StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=42
        ),
        n_jobs=-1,
        refit=True,
        error_score="raise"
    )

    return search


# --------------------------------------------------
# NESTED FIVE-FOLD EVALUATION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("LOGISTIC REGRESSION HYPERPARAMETER TUNING")
    print("=" * 60)

    X, y, folds, filenames, groups = load_dataset()

    print("Feature matrix:", X.shape)
    print("Parameter values:", C_VALUES)

    results = []

    predictions = np.full(len(y), -1, dtype=np.int64)

    tested = np.zeros(len(y), dtype=bool)

    for test_fold in EXPECTED_FOLDS:

        print("\n" + "=" * 60)
        print(f"OUTER FOLD {test_fold}/5")
        print("=" * 60)

        train_idx = np.where(folds != test_fold)[0]
        test_idx = np.where(folds == test_fold)[0]

        X_train = X[train_idx]
        y_train = y[train_idx]

        X_test = X[test_idx]
        y_test = y[test_idx]

        search = create_search()

        start = time.perf_counter()

        # Inner CV uses source groups from outer training data only

        search.fit(
            X_train,
            y_train,
            groups=groups[train_idx]
        )

        tuning_time = time.perf_counter() - start

        best_model = search.best_estimator_

        # Evaluate selected configuration on untouched fold

        fold_predictions = best_model.predict(X_test)

        if tested[test_idx].any():
            raise ValueError("Duplicate outer test assignment.")

        predictions[test_idx] = fold_predictions
        tested[test_idx] = True

        # Outer test metrics

        accuracy = accuracy_score(
            y_test, fold_predictions
        )

        precision = precision_score(
            y_test,
            fold_predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            fold_predictions,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test,
            fold_predictions,
            average="macro",
            zero_division=0
        )

        selected_c = float(
            search.best_params_["classifier__C"]
        )

        results.append({
            "fold": int(test_fold),
            "selected_C": selected_c,
            "inner_best_macro_f1": float(search.best_score_),
            "outer_accuracy": float(accuracy),
            "outer_macro_precision": float(precision),
            "outer_macro_recall": float(recall),
            "outer_macro_f1": float(macro_f1),
            "tuning_seconds": float(tuning_time)
        })

        print("Best C:", selected_c)

        print(
            "Inner CV macro-F1:",
            round(search.best_score_, 4)
        )

        print("Outer test accuracy:", round(accuracy, 4))

        print("Outer test macro-F1:", round(macro_f1, 4))

        print("Tuning time:", round(tuning_time, 2), "seconds")

    if not tested.all():
        raise ValueError("Not all recordings were tested.")

    if np.any(predictions < 0):
        raise ValueError("Missing predictions.")

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "nested_cv_fold_metrics.csv",
        index=False
    )

    prediction_df = pd.DataFrame({
        "filename": filenames,
        "fold": folds,
        "true_label": y,
        "predicted_label": predictions,
        "correct": predictions == y
    })

    prediction_df.to_csv(
        REPORT_DIR / "nested_cv_predictions.csv",
        index=False
    )

    # Mean and standard deviation of outer test metrics

    metric_columns = [
        "outer_accuracy",
        "outer_macro_precision",
        "outer_macro_recall",
        "outer_macro_f1",
        "tuning_seconds"
    ]

    summary = {}

    for metric in metric_columns:

        summary[f"{metric}_mean"] = float(
            results_df[metric].mean()
        )

        summary[f"{metric}_std"] = float(
            results_df[metric].std(ddof=1)
        )

    summary["selected_C_by_fold"] = (
        results_df["selected_C"].tolist()
    )

    summary["evaluation"] = (
        "Nested cross-validation: "
        "5 outer ESC-50 folds and 4 inner grouped stratified folds"
    )

    summary["parameter_grid"] = C_VALUES

    with open(
        REPORT_DIR / "tuning_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING SUMMARY")
    print("=" * 60)

    print(
        results_df[
            [
                "fold",
                "selected_C",
                "outer_accuracy",
                "outer_macro_f1"
            ]
        ].to_string(index=False)
    )

    print("\nMean outer accuracy:",
          round(summary["outer_accuracy_mean"], 4))

    print("Mean outer macro-F1:",
          round(summary["outer_macro_f1_mean"], 4))

    print("Macro-F1 standard deviation:",
          round(summary["outer_macro_f1_std"], 4))

    print("\nSelected C values:",
          summary["selected_C_by_fold"])

    print("\nSaved reports to:", REPORT_DIR)

    print("\nNESTED CV TUNING COMPLETED")

    print("=" * 60)


if __name__ == "__main__":
    main()
