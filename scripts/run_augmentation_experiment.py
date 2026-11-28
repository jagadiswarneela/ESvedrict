from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.preprocessing import load_and_preprocess_audio
from src.advanced_feature_extraction import extract_advanced_features


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "data" / "raw" / "ESC-50-master"

AUDIO_DIR = DATASET_DIR / "audio"

METADATA_FILE = DATASET_DIR / "meta" / "esc50.csv"

ORIGINAL_FEATURE_FILE = (
    ROOT / "data" / "processed"
    / "esc50_advanced_features.npz"
)

AUGMENTED_FEATURE_FILE = (
    ROOT / "data" / "processed"
    / "esc50_augmented_features.npz"
)

REPORT_DIR = ROOT / "reports" / "audio_augmentation"

EXPECTED_FOLDS = [1, 2, 3, 4, 5]

SAMPLE_RATE = 22050

MAX_SHIFT_SECONDS = 0.10

AUGMENTATION_VERSION = "gain_shift_noise_v1"


# --------------------------------------------------
# 1. AUDIO AUGMENTATION
# --------------------------------------------------

def augment_audio(audio, seed):

    rng = np.random.default_rng(seed)

    augmented = np.asarray(
        audio,
        dtype=np.float32
    ).copy()

    # A. Slight volume adjustment

    gain = rng.uniform(0.90, 1.10)

    augmented *= gain

    # B. Small time shift

    max_shift = int(
        MAX_SHIFT_SECONDS * SAMPLE_RATE
    )

    shift = int(
        rng.integers(
            -max_shift,
            max_shift + 1
        )
    )

    shifted = np.zeros_like(augmented)

    if shift > 0:

        shifted[shift:] = augmented[:-shift]

    elif shift < 0:

        shifted[:shift] = augmented[-shift:]

    else:

        shifted = augmented.copy()

    augmented = shifted

    # C. Low-level background noise

    signal_rms = float(
        np.sqrt(np.mean(augmented ** 2))
    )

    if signal_rms > 1e-8:

        snr_db = rng.uniform(25, 35)

        noise = rng.normal(
            0,
            1,
            size=augmented.shape
        ).astype(np.float32)

        noise_rms = float(
            np.sqrt(np.mean(noise ** 2))
        )

        desired_noise_rms = (
            signal_rms / (10 ** (snr_db / 20))
        )

        noise *= desired_noise_rms / noise_rms

        augmented += noise

    return augmented.astype(np.float32)


# --------------------------------------------------
# 2. LOAD AND VERIFY ORIGINAL DATA
# --------------------------------------------------

def load_original_data():

    if not ORIGINAL_FEATURE_FILE.is_file():
        raise FileNotFoundError(
            "Advanced feature dataset not found."
        )

    with np.load(
        ORIGINAL_FEATURE_FILE,
        allow_pickle=False
    ) as data:

        X = data["X"]
        y = data["y"]
        folds = data["folds"]
        filenames = data["filenames"]
        categories = data["categories"]
        feature_names = data["feature_names"]

    metadata = pd.read_csv(METADATA_FILE)

    if X.shape != (2000, 288):
        raise ValueError(f"Unexpected feature shape: {X.shape}")

    if not np.isfinite(X).all():
        raise ValueError("Invalid original features.")

    if metadata["filename"].duplicated().any():
        raise ValueError("Duplicate metadata filenames.")

    # Align metadata to the exact order used by the feature arrays.
    metadata_indexed = metadata.set_index("filename")
    aligned_metadata = metadata_indexed.reindex(filenames)

    if aligned_metadata["src_file"].isna().any():
        raise ValueError("Missing source IDs for one or more recordings.")

    if not np.array_equal(
        y,
        aligned_metadata["target"].to_numpy(dtype=np.int64)
    ):
        raise ValueError("Label mismatch.")

    if not np.array_equal(
        folds,
        aligned_metadata["fold"].to_numpy(dtype=np.int64)
    ):
        raise ValueError("Fold mismatch.")

    if not np.array_equal(
        categories,
        aligned_metadata["category"].to_numpy(dtype=str)
    ):
        raise ValueError("Category mismatch.")

    groups = aligned_metadata["src_file"].to_numpy()

    return (
        X,
        y,
        folds,
        filenames,
        categories,
        feature_names,
        metadata,
        groups
    )


# --------------------------------------------------
# 3. CREATE OR LOAD AUGMENTED FEATURES
# --------------------------------------------------

def create_augmented_features(
    y,
    folds,
    filenames,
    feature_names
):

    if AUGMENTED_FEATURE_FILE.is_file():

        print("\nLoading previously generated augmentations...")

        with np.load(
            AUGMENTED_FEATURE_FILE,
            allow_pickle=False
        ) as data:

            X_aug = data["X_aug"]
            saved_filenames = data["filenames"]
            saved_y = data["y"]
            saved_folds = data["folds"]
            saved_version = str(
                data["augmentation_version"][0]
            )

        if saved_version != AUGMENTATION_VERSION:

            raise ValueError(
                "Augmentation version mismatch. "
                "Inspect the saved augmentation file."
            )

        if not np.array_equal(saved_filenames, filenames):

            raise ValueError("Augmented filenames mismatch.")

        if not np.array_equal(saved_y, y):

            raise ValueError("Augmented labels mismatch.")

        if not np.array_equal(saved_folds, folds):

            raise ValueError("Augmented folds mismatch.")

        if X_aug.shape != (2000, 288):

            raise ValueError("Invalid augmented feature dimensions.")

        if not np.isfinite(X_aug).all():

            raise ValueError("Invalid augmented feature values.")

        print("Cached augmentation features verified.")

        return X_aug

    print("\nGenerating augmented audio features...")

    feature_rows = []

    for index, filename in enumerate(filenames):

        audio_path = AUDIO_DIR / str(filename)

        if not audio_path.is_file():

            raise FileNotFoundError(str(audio_path))

        # Load original audio

        audio = load_and_preprocess_audio(audio_path)

        # Create reproducible augmented version

        augmented_audio = augment_audio(
            audio,
            seed=2026 + index
        )

        # Extract the same 288 features

        features = extract_advanced_features(
            augmented_audio
        )

        if features.shape != (288,):

            raise ValueError(
                f"Invalid feature shape: {filename}"
            )

        feature_rows.append(features)

        if (index + 1) % 100 == 0:

            print(
                f"Augmented {index + 1}/2000 recordings"
            )

    X_aug = np.vstack(feature_rows).astype(np.float32)

    if not np.isfinite(X_aug).all():

        raise ValueError("Invalid augmented feature matrix.")

    np.savez_compressed(
        AUGMENTED_FEATURE_FILE,
        X_aug=X_aug,
        y=y,
        folds=folds,
        filenames=filenames,
        feature_names=feature_names,
        augmentation_version=np.array(
            [AUGMENTATION_VERSION]
        )
    )

    print("Augmented features saved.")

    return X_aug


# --------------------------------------------------
# 4. CREATE THE CLASSIFIER
# --------------------------------------------------

def create_model():

    return Pipeline([

        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=3000,
            solver="lbfgs",
            random_state=42
        ))

    ])


# --------------------------------------------------
# 5. EVALUATE BASELINE AND AUGMENTED MODELS
# --------------------------------------------------

def evaluate_models(
    X,
    X_aug,
    y,
    folds,
    filenames,
    groups
):

    results = []

    oof_baseline = np.full(len(y), -1, dtype=np.int64)

    oof_augmented = np.full(len(y), -1, dtype=np.int64)

    for test_fold in EXPECTED_FOLDS:

        print("\n" + "=" * 60)

        print(f"FOLD {test_fold}/5")

        print("=" * 60)

        # Preserve the official test fold.
        official_train_idx = np.where(
            folds != test_fold
        )[0]

        test_idx = np.where(
            folds == test_fold
        )[0]

        # Remove training recordings whose source IDs also occur
        # in the current test fold.
        test_sources = np.unique(groups[test_idx])

        overlap_mask = np.isin(
            groups[official_train_idx],
            test_sources
        )

        purged_idx = official_train_idx[overlap_mask]

        train_idx = official_train_idx[~overlap_mask]

        # Confirm that no source ID is shared across train and test.
        remaining_overlap = np.intersect1d(
            groups[train_idx],
            groups[test_idx]
        )

        if remaining_overlap.size > 0:
            raise ValueError(
                "Source overlap remains between training and testing."
            )

        print(
            "Original training samples:",
            len(official_train_idx)
        )

        print(
            "Purged overlapping samples:",
            len(purged_idx)
        )

        print(
            "Final training samples:",
            len(train_idx)
        )

        print(
            "Testing samples:",
            len(test_idx)
        )

        X_train = X[train_idx]

        y_train = y[train_idx]

        X_test = X[test_idx]

        y_test = y[test_idx]

        # ------------------------------------------
        # A. BASELINE MODEL
        # ------------------------------------------

        baseline = create_model()

        start = time.perf_counter()

        baseline.fit(
            X_train,
            y_train
        )

        baseline_time = time.perf_counter() - start

        baseline_pred = baseline.predict(X_test)

        # ------------------------------------------
        # B. AUGMENTED MODEL
        # ------------------------------------------

        # Only augmentations corresponding to retained training
        # recordings are included. Test recordings remain untouched.
        X_aug_train = X_aug[train_idx]

        X_combined = np.vstack([
            X_train,
            X_aug_train
        ])

        y_combined = np.concatenate([
            y_train,
            y_train
        ])

        augmented = create_model()

        start = time.perf_counter()

        augmented.fit(
            X_combined,
            y_combined
        )

        augmented_time = time.perf_counter() - start

        # Test only on original, untouched recordings.

        augmented_pred = augmented.predict(X_test)

        # Store out-of-fold predictions

        oof_baseline[test_idx] = baseline_pred

        oof_augmented[test_idx] = augmented_pred

        # ------------------------------------------
        # C. METRICS
        # ------------------------------------------

        baseline_accuracy = accuracy_score(
            y_test,
            baseline_pred
        )

        augmented_accuracy = accuracy_score(
            y_test,
            augmented_pred
        )

        baseline_f1 = f1_score(
            y_test,
            baseline_pred,
            average="macro",
            zero_division=0
        )

        augmented_f1 = f1_score(
            y_test,
            augmented_pred,
            average="macro",
            zero_division=0
        )

        results.append({

            "fold": int(test_fold),

            "baseline_accuracy": float(baseline_accuracy),

            "augmented_accuracy": float(augmented_accuracy),

            "accuracy_delta": float(
                augmented_accuracy - baseline_accuracy
            ),

            "baseline_macro_f1": float(baseline_f1),

            "augmented_macro_f1": float(augmented_f1),

            "macro_f1_delta": float(
                augmented_f1 - baseline_f1
            ),

            "baseline_fit_seconds": float(baseline_time),

            "augmented_fit_seconds": float(augmented_time),

            "original_training_samples": int(len(official_train_idx)),

            "purged_samples": int(len(purged_idx)),

            "final_training_samples": int(len(train_idx)),

            "test_samples": int(len(test_idx))

        })

        print(
            f"Baseline accuracy: {baseline_accuracy:.4f}"
        )

        print(
            f"Augmented accuracy: {augmented_accuracy:.4f}"
        )

        print(
            f"Baseline Macro-F1: {baseline_f1:.4f}"
        )

        print(
            f"Augmented Macro-F1: {augmented_f1:.4f}"
        )

        print(
            f"Macro-F1 difference: {augmented_f1 - baseline_f1:+.4f}"
        )

    if np.any(oof_baseline < 0) or np.any(oof_augmented < 0):

        raise ValueError("Missing out-of-fold predictions.")

    results_df = pd.DataFrame(results)

    return results_df, oof_baseline, oof_augmented


# --------------------------------------------------
# 6. SAVE EXPERIMENT RESULTS
# --------------------------------------------------

def save_results(
    results_df,
    baseline_predictions,
    augmented_predictions,
    y,
    folds,
    filenames
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        REPORT_DIR / "augmentation_fold_metrics.csv",
        index=False
    )

    predictions = pd.DataFrame({

        "filename": filenames,

        "fold": folds,

        "true_label": y,

        "baseline_prediction": baseline_predictions,

        "augmented_prediction": augmented_predictions,

        "baseline_correct": baseline_predictions == y,

        "augmented_correct": augmented_predictions == y

    })

    predictions.to_csv(
        REPORT_DIR / "augmentation_oof_predictions.csv",
        index=False
    )

    summary = {}

    metrics = [
        "baseline_accuracy",
        "augmented_accuracy",
        "accuracy_delta",
        "baseline_macro_f1",
        "augmented_macro_f1",
        "macro_f1_delta"
    ]

    for metric in metrics:

        summary[f"{metric}_mean"] = float(
            results_df[metric].mean()
        )

        summary[f"{metric}_std"] = float(
            results_df[metric].std(ddof=1)
        )

    summary["augmentation"] = AUGMENTATION_VERSION

    # Report the actual retained training sizes after source purging.
    summary["mean_original_training_samples"] = float(
        results_df["original_training_samples"].mean()
    )

    summary["mean_purged_samples"] = float(
        results_df["purged_samples"].mean()
    )

    summary["mean_final_training_samples"] = float(
        results_df["final_training_samples"].mean()
    )

    summary["total_purged_training_samples"] = int(
        results_df["purged_samples"].sum()
    )

    summary["mean_test_samples"] = float(
        results_df["test_samples"].mean()
    )

    summary["evaluation"] = (
        "Five predefined ESC-50 folds; "
        "training samples sharing source IDs with the test fold are purged; "
        "augmented versions of retained training samples only; "
        "original audio used for testing."
    )

    with open(
        REPORT_DIR / "augmentation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    return summary


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

def main():

    print("=" * 60)

    print("ESC-50 AUDIO AUGMENTATION EXPERIMENT")

    print("=" * 60)

    (
        X,
        y,
        folds,
        filenames,
        categories,
        feature_names,
        metadata,
        groups
    ) = load_original_data()

    print("Original features:", X.shape)

    # Diagnose the documented metadata exceptions.
    source_fold_counts = (
        metadata.groupby("src_file")["fold"].nunique()
    )

    overlapping_sources = source_fold_counts[source_fold_counts > 1]

    print(
        "Source IDs spanning multiple folds:",
        len(overlapping_sources)
    )

    print(
        "These sources will be purged from training "
        "whenever they occur in the test fold."
    )

    print("Original source IDs aligned with feature rows: verified.")

    # Generate or load augmented features

    X_aug = create_augmented_features(
        y,
        folds,
        filenames,
        feature_names
    )

    print("Augmented features:", X_aug.shape)

    # Run controlled experiment with source-overlap purging

    results, baseline_pred, augmented_pred = evaluate_models(
        X,
        X_aug,
        y,
        folds,
        filenames,
        groups
    )

    summary = save_results(
        results,
        baseline_pred,
        augmented_pred,
        y,
        folds,
        filenames
    )

    # Display comparison

    print("\n" + "=" * 60)

    print("AUDIO AUGMENTATION RESULTS")

    print("=" * 60)

    print(
        results[
            [
                "fold",
                "baseline_accuracy",
                "augmented_accuracy",
                "baseline_macro_f1",
                "augmented_macro_f1",
                "macro_f1_delta",
                "purged_samples",
                "final_training_samples"
            ]
        ].to_string(index=False)
    )

    print("\nMean baseline accuracy:",
          round(summary["baseline_accuracy_mean"], 4))

    print("Mean augmented accuracy:",
          round(summary["augmented_accuracy_mean"], 4))

    print("Mean baseline Macro-F1:",
          round(summary["baseline_macro_f1_mean"], 4))

    print("Mean augmented Macro-F1:",
          round(summary["augmented_macro_f1_mean"], 4))

    print("Mean Macro-F1 improvement:",
          round(summary["macro_f1_delta_mean"], 4))

    print("Mean final training samples:",
          round(summary["mean_final_training_samples"], 1))

    print("Total purged training samples:",
          summary["total_purged_training_samples"])

    print("\nReports saved to:", REPORT_DIR)

    print("\nAUDIO AUGMENTATION EXPERIMENT COMPLETED")

    print("=" * 60)


if __name__ == "__main__":
    main()
