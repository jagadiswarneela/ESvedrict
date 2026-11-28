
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

RESULTS_DIR.mkdir(exist_ok=True)

SAMPLE_RATE = 16000
SEGMENT_SECONDS = 5
HOP_SECONDS = 2.5

EXPECTED_LABELS = {
    "Audio_file_of_cat_meowing.wav": "cat",
    "Clock_ticking.wav": "clock_tick",
    "Helicopter_over_quiet_n.wav": "helicopter",
    "Man_coughing.wav": "coughing",
    "Single_Cow_Moo.wav": "cow",
    "Single_Frog_Croak.wav": "frog",
    "Typing_-_Model_F_122_1984.wav": "keyboard_typing",
    "Washing_machine.wav": "washing_machine"
}

print("=" * 65)
print("EXTERNAL AUDIO TESTING - YAMNET BATCH 2")
print("=" * 65)

X = np.load(FEATURES_PATH)
y = np.load(LABELS_PATH)

print("Training data shape:", X.shape)
print("Number of classes:", len(np.unique(y)))

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000))
])

print("\nTraining Logistic Regression on ESC-50...")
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


results = []

audio_files = sorted(AUDIO_DIR.glob("*.wav"))

if not audio_files:
    raise FileNotFoundError(f"No WAV files found in {AUDIO_DIR}")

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

    mean_probabilities = np.mean(segment_probabilities, axis=0)

    top_indices = np.argsort(mean_probabilities)[::-1][:3]

    predicted_label = model.classes_[top_indices[0]]
    confidence = mean_probabilities[top_indices[0]]

    expected_label = EXPECTED_LABELS.get(audio_path.name, "unknown")

    print("\nExpected:", expected_label)
    print("\nTop 3 predictions:")

    for rank, index in enumerate(top_indices, start=1):
        label = model.classes_[index]
        probability = mean_probabilities[index]

        print(f"{rank}. {label}: {probability * 100:.2f}%")

    results.append({
        "filename": audio_path.name,
        "expected_label": expected_label,
        "predicted_label": predicted_label,
        "correct": predicted_label == expected_label,
        "confidence": round(float(confidence), 4),
        "duration_seconds": round(duration, 2),
        "segments": len(segments)
    })


results_df = pd.DataFrame(results)

output_path = RESULTS_DIR / "external_audio_batch2_predictions.csv"

results_df.to_csv(output_path, index=False)

print("\n" + "=" * 65)
print("BATCH 2 EXTERNAL AUDIO RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nExact matches:", results_df["correct"].sum(), "/", len(results_df))
print("Results saved to:", output_path)

print("\nBATCH 2 TESTING COMPLETED!")
