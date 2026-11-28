
from pathlib import Path
import argparse
import subprocess
import numpy as np
import pandas as pd
import librosa
import tensorflow_hub as hub
import imageio_ffmpeg

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parent.parent


def convert_audio(batch_dir):
    original_dir = batch_dir / "originals"
    converted_dir = batch_dir / "converted"
    converted_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    supported = {".ogg", ".oga", ".flac", ".mp3", ".m4a", ".wav"}

    for source in original_dir.iterdir():
        if source.suffix.lower() not in supported:
            continue

        output = converted_dir / f"{source.stem}.wav"

        if source.resolve() == output.resolve():
            continue

        subprocess.run([
            ffmpeg, "-y", "-i", str(source),
            "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", str(output)
        ], check=True, stdout=subprocess.DEVNULL,
           stderr=subprocess.DEVNULL)

        print(f"Converted: {source.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()

    batch_dir = ROOT / "data/external_audio" / f"batch_{args.batch}"
    original_dir = batch_dir / "originals"
    converted_dir = batch_dir / "converted"

    if not original_dir.exists():
        raise FileNotFoundError(
            f"Create this folder first: {original_dir}"
        )

    # Expected labels are stored in this CSV.
    labels_file = batch_dir / "expected_labels.csv"

    if not labels_file.exists():
        raise FileNotFoundError(
            f"Create expected_labels.csv inside {batch_dir}"
        )

    labels_df = pd.read_csv(labels_file)

    if not {"filename", "expected_label"}.issubset(labels_df.columns):
        raise ValueError(
            "CSV needs filename and expected_label columns."
        )

    if labels_df["filename"].duplicated().any():
        raise ValueError("Duplicate filenames in expected_labels.csv")

    print("\nSTEP 1: CONVERTING AUDIO")
    convert_audio(batch_dir)

    # Load training data and fit classifier once.
    print("\nSTEP 2: TRAINING CLASSIFIER")

    X = np.load(ROOT / "data/processed/yamnet_features.npy")
    y = np.load(ROOT / "data/processed/yamnet_labels.npy")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=5000))
    ])

    model.fit(X, y)

    print("Classifier trained.")

    # Load YAMNet once.
    print("\nSTEP 3: LOADING YAMNET")
    yamnet = hub.load("https://tfhub.dev/google/yamnet/1")

    results = []

    print("\nSTEP 4: CLASSIFYING RECORDINGS")

    for _, row in labels_df.iterrows():
        filename = str(row["filename"])
        expected = str(row["expected_label"]).strip()

        audio_path = converted_dir / f"{Path(filename).stem}.wav"

        if not audio_path.exists():
            print(f"SKIPPED: {filename} — converted file not found")
            continue

        waveform, sr = librosa.load(
            audio_path, sr=16000, mono=True
        )

        if len(waveform) == 0:
            print(f"SKIPPED: {filename} — empty audio")
            continue

        window_size = 5 * sr
        hop_size = int(2.5 * sr)

        if len(waveform) <= window_size:
            segments = [waveform]
        else:
            segments = [
                waveform[start:start + window_size]
                for start in range(
                    0, len(waveform) - window_size + 1, hop_size
                )
            ]

            if (len(waveform) - window_size) % hop_size != 0:
                segments.append(waveform[-window_size:])

        embeddings = []

        for segment in segments:
            _, segment_embeddings, _ = yamnet(
                segment.astype(np.float32)
            )
            embeddings.append(
                segment_embeddings.numpy().mean(axis=0)
            )

        probabilities = model.predict_proba(
            np.asarray(embeddings)
        )

        average_probabilities = probabilities.mean(axis=0)

        classes = model.named_steps["classifier"].classes_
        best_index = np.argmax(average_probabilities)

        predicted = str(classes[best_index])
        confidence = float(average_probabilities[best_index])

        results.append({
            "filename": filename,
            "expected_label": expected,
            "predicted_label": predicted,
            "correct": predicted == expected,
            "confidence": confidence,
            "duration_seconds": len(waveform) / sr,
            "segments": len(segments)
        })

        print(
            f"{filename}: expected={expected}, "
            f"predicted={predicted}, confidence={confidence:.2%}"
        )

    # Save reports separately for every batch.
    output_dir = ROOT / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    predictions_file = (
        output_dir / f"external_audio_batch{args.batch}_predictions.csv"
    )
    errors_file = (
        output_dir / f"external_audio_batch{args.batch}_errors.csv"
    )
    summary_file = (
        output_dir / f"external_audio_batch{args.batch}_summary.csv"
    )

    results_df.to_csv(predictions_file, index=False)

    errors_df = results_df[
        results_df["correct"] == False
    ]
    errors_df.to_csv(errors_file, index=False)

    total = len(results_df)
    correct = int(results_df["correct"].sum()) if total else 0
    accuracy = correct / total if total else 0

    summary_df = pd.DataFrame([{
        "batch": args.batch,
        "total_recordings": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": accuracy,
        "mean_confidence": (
            results_df["confidence"].mean() if total else 0
        )
    }])

    summary_df.to_csv(summary_file, index=False)

    print("\n========== BATCH SUMMARY ==========")
    print(f"Total recordings: {total}")
    print(f"Correct: {correct}")
    print(f"Incorrect: {total - correct}")
    print(f"Accuracy: {accuracy:.2%}")
    print("\nSaved:")
    print(predictions_file)
    print(errors_file)
    print(summary_file)


if __name__ == "__main__":
    main()
