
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
AUDIO_DIR = ROOT / "data" / "external_audio" / "wav"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

SAMPLE_RATE = 16000
SEGMENT_SECONDS = 5
HOP_SECONDS = 2.5

print("=" * 65)
print("EXTERNAL AUDIO TESTING - YAMNET")
print("=" * 65)

# Load ESC-50 training data
X = np.load(FEATURES_PATH)
y = np.load(LABELS_PATH)

print("Training data shape:", X.shape)
print("Number of classes:", len(np.unique(y)))

# Train the same Logistic Regression pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000))
])

print("\nTraining model on all ESC-50 samples...")
model.fit(X, y)
print("Training completed!")

# Load pretrained YAMNet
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


results = []

audio_files = sorted(AUDIO_DIR.glob("*.wav"))

if not audio_files:
    raise FileNotFoundError(
        f"No WAV files found in {AUDIO_DIR}"
    )

for audio_path in audio_files:

    print("\n" + "-" * 65)
    print("Testing:", audio_path.name)

    waveform, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    duration = len(waveform) / SAMPLE_RATE

    segments = split_audio(waveform)

    print(f"Duration: {duration:.2f} seconds")
    print("Number of segments:", len(segments))

    segment_probabilities = []

    for segment in segments:
        embedding = extract_embedding(segment)
        probabilities = model.predict_proba(
            embedding.reshape(1, -1)
        )[0]

        segment_probabilities.append(probabilities)

    # Average probabilities across audio segments
    mean_probabilities = np.mean(
        segment_probabilities,
        axis=0
    )

    top_indices = np.argsort(mean_probabilities)[::-1][:3]

    predicted_label = model.classes_[top_indices[0]]
    confidence = mean_probabilities[top_indices[0]]

    print("\nTop 3 predictions:")

    for rank, index in enumerate(top_indices, start=1):
        label = model.classes_[index]
        probability = mean_probabilities[index]

        print(
            f"{rank}. {label}: {probability * 100:.2f}%"
        )

    results.append({
        "filename": audio_path.name,
        "duration_seconds": round(duration, 2),
        "segments": len(segments),
        "predicted_label": predicted_label,
        "confidence": round(float(confidence), 4)
    })


# Save results
results_df = pd.DataFrame(results)

output_path = RESULTS_DIR / "external_audio_predictions.csv"

results_df.to_csv(output_path, index=False)

print("\n" + "=" * 65)
print("EXTERNAL AUDIO TEST RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nResults saved to:", output_path)
print("\nEXTERNAL AUDIO TESTING COMPLETED!")
