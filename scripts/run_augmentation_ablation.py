
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from src.preprocessing import load_and_preprocess_audio
from src.advanced_feature_extraction import extract_advanced_features

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "data" / "raw" / "ESC-50-master"

AUDIO_DIR = DATASET_DIR / "audio"

METADATA_FILE = DATASET_DIR / "meta" / "esc50.csv"

ORIGINAL_FILE = (
    ROOT / "data" / "processed" /
    "esc50_advanced_features.npz"
)

COMBINED_FILE = (
    ROOT / "data" / "processed" /
    "esc50_augmented_features.npz"
)

ABLATION_FILE = (
    ROOT / "data" / "processed" /
    "esc50_augmentation_ablation_features.npz"
)

REPORT_DIR = ROOT / "reports" / "audio_augmentation_ablation"

EXPECTED_FOLDS = [1, 2, 3, 4, 5]

SAMPLE_RATE = 22050

MODES = ["gain", "shift", "noise", "combined"]


# --------------------------------------------------
# 1. LOAD AND VALIDATE ORIGINAL DATA
# --------------------------------------------------

def load_original_data():

    with np.load(ORIGINAL_FILE, allow_pickle=False) as data:

        X = data["X"]
        y = data["y"]
        folds = data["folds"]
        filenames = data["filenames"]
        feature_names = data["feature_names"]

    metadata = pd.read_csv(METADATA_FILE)

    aligned = metadata.set_index("filename").reindex(filenames)

    if aligned["src_file"].isna().any():
        raise ValueError("Missing source IDs.")

    if not np.array_equal(y, aligned["target"].to_numpy(dtype=np.int64)):
        raise ValueError("Label mismatch.")

    if not np.array_equal(folds, aligned["fold"].to_numpy(dtype=np.int64)):
        raise ValueError("Fold mismatch.")

    if X.shape != (2000, 288):
        raise ValueError("Unexpected original feature shape.")

    if not np.isfinite(X).all():
        raise ValueError("Invalid original features.")

    groups = aligned["src_file"].to_numpy()

    return X, y, folds, filenames, groups, feature_names


# --------------------------------------------------
# 2. INDIVIDUAL AUGMENTATION METHODS
# --------------------------------------------------

def augment_audio(audio, seed, mode):

    rng = np.random.default_rng(seed)

    audio = np.asarray(audio, dtype=np.float32).copy()

    # Gain adjustment

    if mode == "gain":

        gain = rng.uniform(0.90, 1.10)

        audio *= gain

    # Time shifting

    elif mode == "shift":

        max_shift = int(0.10 * SAMPLE_RATE)

        shift = int(
            rng.integers(-max_shift, max_shift + 1)
        )

        shifted = np.zeros_like(audio)

        if shift > 0:
            shifted[shift:] = audio[:-shift]

        elif shift < 0:
            shifted[:shift] = audio[-shift:]

        else:
            shifted = audio.copy()

        audio = shifted

    # Background noise

    elif mode == "noise":

        signal_rms = float(np.sqrt(np.mean(audio ** 2)))

        if signal_rms > 1e-8:

            snr_db = rng.uniform(25, 35)

            noise = rng.normal(
                0, 1, size=audio.shape
            ).astype(np.float32)

            noise_rms = float(
                np.sqrt(np.mean(noise ** 2))
            )

            desired_noise_rms = (
                signal_rms / (10 ** (snr_db / 20))
            )

            noise *= desired_noise_rms / noise_rms

            audio += noise

    else:

        raise ValueError(f"Unknown augmentation: {mode}")

    return audio.astype(np.float32)


# --------------------------------------------------
# 3. LOAD OR GENERATE INDIVIDUAL FEATURES
# --------------------------------------------------

def get_augmentation_features(
    filenames,
    y,
    folds,
    feature_names
):

    if ABLATION_FILE.is_file():

        with np.load(
            ABLATION_FILE,
            allow_pickle=False
        ) as data:

            saved_filenames = data["filenames"]
            saved_y = data["y"]
            saved_folds = data["folds"]

            result = {
                mode: data[f"X_{mode}"].copy()
                for mode in ["gain", "shift", "noise"]
            }

        if not np.array_equal(saved_filenames, filenames):
            raise ValueError("Cached filenames mismatch.")

        if not np.array_equal(saved_y, y):
            raise ValueError("Cached labels mismatch.")

        if not np.array_equal(saved_folds, folds):
            raise ValueError("Cached folds mismatch.")

        for mode, matrix in result.items():

            if matrix.shape != (2000, 288):
                raise ValueError(f"Invalid cached {mode} features.")

            if not np.isfinite(matrix).all():
                raise ValueError(f"Invalid values in {mode} features.")

        print("Individual augmentation cache loaded.")

        return result

    result = {
        "gain": [],
        "shift": [],
        "noise": []
    }

    offsets = {
        "gain": 101,
        "shift": 202,
        "noise": 303
    }

    for index, filename in enumerate(filenames):

        audio_path = AUDIO_DIR / str(filename)

        audio = load_and_preprocess_audio(audio_path)

        for mode in ["gain", "shift", "noise"]:

            augmented_audio = augment_audio(
                audio,
                seed=2026 + index * 10 + offsets[mode],
                mode=mode
            )

            features = extract_advanced_features(
                augmented_audio
            )

            if features.shape != (288,):
                raise ValueError(f"Invalid features: {filename}")

            result[mode].append(features)

        if (index + 1) % 100 == 0:

            print(
                f"Processed {index + 1}/2000 recordings"
            )

    for mode in result:

        result[mode] = np.vstack(
            result[mode]
        ).astype(np.float32)

    np.savez_compressed(
        ABLATION_FILE,
        X_gain=result["gain"],
        X_shift=result["shift"],
        X_noise=result["noise"],
        filenames=filenames,
        y=y,
        folds=folds,
        feature_names=feature_names
    )

    print("Individual augmentation features saved.")

    return result


# --------------------------------------------------
# 4. LOAD PREVIOUS COMBINED AUGMENTATION
# --------------------------------------------------

def load_combined_features(filenames, y, folds):

    if not COMBINED_FILE.is_file():
        raise FileNotFoundError(
            "Previous combined augmentation file not found."
        )

    with np.load(COMBINED_FILE, allow_pickle=False) as data:

        X_combined = data["X_aug"]

        saved_filenames = data["filenames"]

        saved_y = data["y"]

        saved_folds = data["folds"]

    if not np.array_equal(saved_filenames, filenames):
        raise ValueError("Combined filenames mismatch.")

    if not np.array_equal(saved_y, y):
        raise ValueError("Combined labels mismatch.")

    if not np.array_equal(saved_folds, folds):
        raise ValueError("Combined folds mismatch.")

    if X_combined.shape != (2000, 288):
        raise ValueError("Invalid combined feature shape.")

    return X_combined


# --------------------------------------------------
# 5. MODEL
# --------------------------------------------------

def create_model():

    return Pipeline([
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


# --------------------------------------------------
# 6. EVALUATE ALL CONFIGURATIONS
# --------------------------------------------------

def main():

    print("=" * 60)
    print("AUDIO AUGMENTATION ABLATION EXPERIMENT")
    print("=" * 60)

    X, y, folds, filenames, groups, feature_names = (
        load_original_data()
    )

    print("Original features:", X.shape)

    augmented_features = get_augmentation_features(
        filenames,
        y,
        folds,
        feature_names
    )

    X_combined = load_combined_features(
        filenames,
        y,
        folds
    )

    variants = {
        "Baseline": None,
        "Gain only": augmented_features["gain"],
        "Time shift only": augmented_features["shift"],
        "Noise only": augmented_features["noise"],
        "Combined": X_combined
    }

    results = []

    predictions = {
        name: np.full(len(y), -1, dtype=np.int64)
        for name in variants
    }

    for test_fold in EXPECTED_FOLDS:

        print("\n" + "=" * 60)

        print(f"FOLD {test_fold}/5")

        print("=" * 60)

        official_train = np.where(folds != test_fold)[0]

        test_idx = np.where(folds == test_fold)[0]

        # Purge original sources shared with the test fold

        test_sources = np.unique(groups[test_idx])

        overlap = np.isin(
            groups[official_train],
            test_sources
        )

        train_idx = official_train[~overlap]

        print("Original training:", len(official_train))
        print("Purged:", int(overlap.sum()))
        print("Final training:", len(train_idx))
        print("Testing:", len(test_idx))

        # Baseline uses original recordings only

        for variant_name, X_aug in variants.items():

            model = create_model()

            if X_aug is None:

                X_train = X[train_idx]
                y_train = y[train_idx]

            else:

                X_train = np.vstack([
                    X[train_idx],
                    X_aug[train_idx]
                ])

                y_train = np.concatenate([
                    y[train_idx],
                    y[train_idx]
                ])

            start = time.perf_counter()

            model.fit(X_train, y_train)

            training_time = time.perf_counter() - start

            # Only original untouched test recordings

            pred = model.predict(X[test_idx])

            predictions[variant_name][test_idx] = pred

            accuracy = accuracy_score(y[test_idx], pred)

            macro_f1 = f1_score(
                y[test_idx],
                pred,
                average="macro",
                zero_division=0
            )

            results.append({
                "fold": test_fold,
                "variant": variant_name,
                "accuracy": float(accuracy),
                "macro_f1": float(macro_f1),
                "training_samples": len(y_train),
                "purged_samples": int(overlap.sum()),
                "training_seconds": float(training_time)
            })

            print(
                f"{variant_name}: "
                f"Accuracy={accuracy:.4f} | "
                f"Macro-F1={macro_f1:.4f}"
            )

    if any(np.any(p < 0) for p in predictions.values()):
        raise ValueError("Missing out-of-fold predictions.")

    # --------------------------------------------------
    # 7. SAVE RESULTS
    # --------------------------------------------------

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    fold_df = pd.DataFrame(results)

    fold_df.to_csv(
        REPORT_DIR / "ablation_fold_metrics.csv",
        index=False
    )

    prediction_df = pd.DataFrame({
        "filename": filenames,
        "fold": folds,
        "true_label": y
    })

    for name, pred in predictions.items():

        column = (
            name.lower()
            .replace(" ", "_")
            + "_prediction"
        )

        prediction_df[column] = pred

    prediction_df.to_csv(
        REPORT_DIR / "ablation_oof_predictions.csv",
        index=False
    )

    # Summary of each configuration

    summary = (
        fold_df.groupby("variant")
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std")
        )
        .reset_index()
        .sort_values("macro_f1_mean", ascending=False)
    )

    summary.to_csv(
        REPORT_DIR / "ablation_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)

    print("AUGMENTATION ABLATION RESULTS")

    print("=" * 60)

    print(summary.round(4).to_string(index=False))

    print("\nSaved reports to:", REPORT_DIR)

    print("\nABLATION EXPERIMENT COMPLETED")

    print("=" * 60)


if __name__ == "__main__":
    main()
