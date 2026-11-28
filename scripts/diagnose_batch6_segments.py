from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import tensorflow_hub as hub

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent

BATCH = 6
TARGET_FILES = ["Thunder.ogg", "Train.wav"]

def main():
    X = np.load(ROOT / "data/processed/yamnet_features.npy")
    y = np.load(ROOT / "data/processed/yamnet_labels.npy")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=5000))
    ])
    model.fit(X, y)

    yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
    converted = ROOT / "data/external_audio" / f"batch_{BATCH}" / "converted"

    rows = []
    sr = 16000
    window_size = 5 * sr
    hop_size = int(2.5 * sr)

    for filename in TARGET_FILES:
        path = converted / f"{Path(filename).stem}.wav"

        if not path.exists():
            print(f"Missing: {path}")
            continue

        waveform, _ = librosa.load(path, sr=sr, mono=True)

        if len(waveform) <= window_size:
            starts = [0]
        else:
            starts = list(range(0, len(waveform) - window_size + 1, hop_size))
            if (len(waveform) - window_size) % hop_size != 0:
                starts.append(len(waveform) - window_size)

        print(f"\nAnalyzing {filename}: {len(starts)} segments")

        for number, start in enumerate(starts, 1):
            segment = waveform[start:start + window_size]

            _, embeddings, _ = yamnet(segment.astype(np.float32))
            feature = embeddings.numpy().mean(axis=0).reshape(1, -1)

            probabilities = model.predict_proba(feature)[0]
            classes = model.named_steps["classifier"].classes_
            best = int(np.argmax(probabilities))

            rows.append({
                "filename": filename,
                "segment_number": number,
                "start_seconds": round(start / sr, 2),
                "end_seconds": round((start + len(segment)) / sr, 2),
                "top_prediction": str(classes[best]),
                "confidence": float(probabilities[best])
            })

            print(
                f"Segment {number}: {classes[best]} "
                f"({probabilities[best]:.2%})"
            )

    output = ROOT / "results" / "external_audio_batch6_segment_predictions.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"\nSaved: {output}")

if __name__ == "__main__":
    main()
