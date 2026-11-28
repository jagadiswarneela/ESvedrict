
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import tensorflow_hub as hub

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent

X = np.load(ROOT / "data/processed/yamnet_features.npy")
y = np.load(ROOT / "data/processed/yamnet_labels.npy")

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000))
])

model.fit(X, y)

yamnet = hub.load("https://tfhub.dev/google/yamnet/1")

audio_path = (
    ROOT / "data/external_audio/batch_3/converted/Chinook_helicopter.wav"
)

waveform, sr = librosa.load(audio_path, sr=16000, mono=True)

window_size = 5 * sr
hop_size = int(2.5 * sr)

embeddings = []

for start in range(0, len(waveform), hop_size):
    segment = waveform[start:start + window_size]

    if len(segment) == 0:
        continue

    scores, segment_embeddings, spectrogram = yamnet(segment.astype(np.float32))

    embedding = segment_embeddings.numpy().mean(axis=0)
    embeddings.append(embedding)

embeddings = np.array(embeddings)

probabilities = model.predict_proba(embeddings)
average_probabilities = probabilities.mean(axis=0)

best_index = np.argmax(average_probabilities)

predicted_label = model.classes_[best_index]
confidence = average_probabilities[best_index]

print("\nBATCH 3 HELICOPTER TEST")
print("----------------------")
print("Expected label: helicopter")
print("Predicted label:", predicted_label)
print("Confidence:", round(float(confidence) * 100, 2), "%")
print("Duration:", round(len(waveform) / sr, 2), "seconds")
print("Segments:", len(embeddings))

top_indices = np.argsort(average_probabilities)[::-1][:5]

print("\nTOP 5 PREDICTIONS")

for index in top_indices:
    print(
        model.classes_[index],
        round(float(average_probabilities[index]) * 100, 2), "%"
    )

results = pd.DataFrame([{
    "filename": audio_path.name,
    "expected_label": "helicopter",
    "predicted_label": predicted_label,
    "correct": predicted_label == "helicopter",
    "confidence": confidence,
    "segments": len(embeddings)
}])

output_path = ROOT / "results/external_audio_batch3_predictions.csv"
results.to_csv(output_path, index=False)

print("\nSaved:", output_path)
