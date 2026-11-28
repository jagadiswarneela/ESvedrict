
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import tensorflow_hub as hub

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parent.parent

FEATURES_PATH = ROOT / "data" / "processed" / "yamnet_features.npy"
LABELS_PATH = ROOT / "data" / "processed" / "yamnet_labels.npy"

AUDIO_DIR = ROOT / "data" / "external_audio" / "batch_2" / "converted"
RESULTS_DIR = ROOT / "results"

SAMPLE_RATE = 16000
SEGMENT_SECONDS = 5
HOP_SECONDS = 2.5

TARGET_FILES = [
    "Helicopter_over_quiet_n.wav",
    "Man_coughing.wav"
]

RESULTS_DIR.mkdir(exist_ok=True)

print("=" * 65)
print("EXTERNAL AUDIO ERROR DIAGNOSTICS")
print("=" * 65)

X = np.load(FEATURES_PATH)
y = np.load(LABELS_PATH)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000))
])

print("\nTraining classifier...")
model.fit(X, y)
print("Training completed!")

print("\nLoading YAMNet...")
yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
print("YAMNet loaded!")


def split_audio(waveform):
    segment_length = SEGMENT_SECONDS * SAMPLE_RATE
    hop_length = int(HOP_SECONDS * SAMPLE_RATE)

    if len(waveform) <= segment_length:
        return [waveform]

    starts = list(
        range(0, len(waveform) - segment_length + 1, hop_length)
    )

    final_start = len(waveform) - segment_length

    if starts[-1] != final_start:
        starts.append(final_start)

    return [
        waveform[start:start + segment_length]
        for start in starts
    ]


def extract_embedding(waveform):
    waveform = waveform.astype(np.float32)
    scores, embeddings, spectrogram = yamnet(waveform)
    return embeddings.numpy().mean(axis=0)


all_results = []

for filename in TARGET_FILES:

    audio_path = AUDIO_DIR / filename

    print("\n" + "=" * 65)
    print("ANALYZING:", filename)
    print("=" * 65)

    waveform, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    segments = split_audio(waveform)

    print("Total segments:", len(segments))

    for index, segment in enumerate(segments, start=1):

        embedding = extract_embedding(segment)

        probabilities = model.predict_proba(
            embedding.reshape(1, -1)
        )[0]

        top_indices = np.argsort(probabilities)[::-1][:5]

        predicted_label = model.classes_[top_indices[0]]
        confidence = probabilities[top_indices[0]]

        start_time = (index - 1) * HOP_SECONDS
        end_time = min(
            start_time + SEGMENT_SECONDS,
            len(waveform) / SAMPLE_RATE
        )

        print(
            f"\nSegment {index}: "
            f"{start_time:.2f}s - {end_time:.2f}s"
        )

        for rank, class_index in enumerate(top_indices, start=1):

            label = model.classes_[class_index]
            probability = probabilities[class_index]

            print(
                f"{rank}. {label}: "
                f"{probability * 100:.2f}%"
            )

        all_results.append({
            "filename": filename,
            "segment": index,
            "start_seconds": round(start_time, 2),
            "end_seconds": round(end_time, 2),
            "predicted_label": predicted_label,
            "confidence": round(float(confidence), 4)
        })


results_df = pd.DataFrame(all_results)

output_path = RESULTS_DIR / "external_audio_error_diagnostics.csv"

results_df.to_csv(output_path, index=False)

print("\n" + "=" * 65)
print("DIAGNOSTICS COMPLETED")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nSaved to:", output_path)
