	
import os
import csv
import numpy as np
import librosa
import tensorflow_hub as hub
from pathlib import Path

# ==========================================
# PATH CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

AUDIO_DIR = ROOT / "data" / "raw" / "ESC-50-master" / "audio"
METADATA_FILE = ROOT / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv"

OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# LOAD METADATA
# ==========================================

with open(METADATA_FILE, "r", newline="", encoding="utf-8") as file:
    metadata = list(csv.DictReader(file))

print("=" * 55)
print("YAMNET EMBEDDING EXTRACTION")
print("=" * 55)

print("Total metadata records:", len(metadata))

if len(metadata) != 2000:
    raise ValueError("Expected 2000 metadata records!")

# ==========================================
# LOAD PRETRAINED YAMNET
# ==========================================

print("\nLoading pretrained YAMNet model...")

yamnet = hub.load("https://tfhub.dev/google/yamnet/1")

print("YAMNet model loaded successfully!")

# ==========================================
# EXTRACT EMBEDDINGS
# ==========================================

features = []
labels = []
filenames = []

for index, row in enumerate(metadata):

    filename = row["filename"]
    category = row["category"]

    audio_path = AUDIO_DIR / filename

    if not audio_path.exists():
        raise FileNotFoundError(audio_path)

    # Load mono audio at 16 kHz
    waveform, sample_rate = librosa.load(
        audio_path,
        sr=16000,
        mono=True
    )

    # Pass audio through YAMNet
    scores, embeddings, spectrogram = yamnet(waveform)

    # Convert frame embeddings into one vector
    embedding = embeddings.numpy().mean(axis=0)

    features.append(embedding)
    labels.append(category)
    filenames.append(filename)

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/2000 audio files")

# ==========================================
# CONVERT TO NUMPY ARRAYS
# ==========================================

X = np.array(features, dtype=np.float32)
y = np.array(labels)
file_names = np.array(filenames)

# ==========================================
# SAVE RESULTS
# ==========================================

np.save(OUTPUT_DIR / "yamnet_features.npy", X)
np.save(OUTPUT_DIR / "yamnet_labels.npy", y)
np.save(OUTPUT_DIR / "yamnet_filenames.npy", file_names)

# ==========================================
# FINAL REPORT
# ==========================================

print("\n" + "=" * 55)
print("YAMNET EXTRACTION COMPLETED")
print("=" * 55)

print("Feature matrix shape:", X.shape)
print("Labels shape:", y.shape)
print("Unique classes:", len(np.unique(y)))
print("Total processed files:", len(file_names))

print("\nSaved files:")
print("1. yamnet_features.npy")
print("2. yamnet_labels.npy")
print("3. yamnet_filenames.npy")

print("\nOutput directory:", OUTPUT_DIR)
print("=" * 55)
