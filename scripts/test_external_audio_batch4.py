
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

audio_path = ROOT / "data/external_audio/batch_4/converted/Cough_1.wav"

waveform, sr = librosa.load(audio_path, sr=16000, mono=True)

window_size = 5 * sr
hop_size = int(2.5 * sr)

embeddings = []

if len(waveform) <= window_size:
    segments = [waveform]
else:
    segments = [
        waveform[start:start + window_size]
        for start in range(0, len(waveform) - window_size + 1, hop_size)
    ]

    if len(waveform) > window_size and (
        len(waveform) - window_size
    ) % hop_size != 0:
        segments.append(waveform[-window_size:])

for segment in segments:
    _, segment_embeddings, _ = yamnet(segment.astype(np.float32))
    embeddings.append(segment_embeddings.numpy().mean(axis=0))

embeddings = np.array(embeddings)

probabilities = model.predict_proba(embeddings)
average_probabilities = probabilities.mean(axis=0)

classes = model.named_steps["classifier"].classes_
top_indices = np.argsort(average_probabilities)[::-1][:5]

predicted_label = classes[top_indices[0]]
confidence = average_probabilities[top_indices[0]]

print("\nBATCH 4 COUGH TEST")
print("------------------")
print("Expected: coughing")
print("Predicted:", predicted_label)
print(f"Confidence: {confidence:.2%}")
print("Duration:", round(len(waveform) / sr, 2), "seconds")
print("Segments:", len(segments))

print("\nTOP 5 PREDICTIONS")
for index in top_indices:
    print(f"{classes[index]}: {average_probabilities[index]:.2%}")

results = pd.DataFrame([{
    "filename": audio_path.name,
    "expected_label": "coughing",
    "predicted_label": predicted_label,
    "correct": predicted_label == "coughing",
    "confidence": confidence,
    "duration_seconds": len(waveform) / sr,
    "segments": len(segments)
}])

output_path = ROOT / "results/external_audio_batch4_predictions.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(output_path, index=False)

print("\nSaved:", output_path)
