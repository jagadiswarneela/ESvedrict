
import numpy as np
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
META = ROOT / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv"

# Load extracted data
X = np.load(DATA / "yamnet_features.npy")
y = np.load(DATA / "yamnet_labels.npy")
filenames = np.load(DATA / "yamnet_filenames.npy")

# Load original metadata
with open(META, "r", newline="", encoding="utf-8") as f:
    metadata = list(csv.DictReader(f))

print("=" * 55)
print("YAMNET DATASET VALIDATION")
print("=" * 55)

# Shape validation
print("\nFeature shape:", X.shape)
print("Label shape:", y.shape)
print("Filename shape:", filenames.shape)

assert X.shape == (2000, 1024)
assert y.shape == (2000,)
assert filenames.shape == (2000,)

# Check numerical values
print("\nAll values finite:", np.isfinite(X).all())
assert np.isfinite(X).all()

# Check filename alignment
metadata_filenames = np.array(
    [row["filename"] for row in metadata]
)

print("Filename alignment:", np.array_equal(
    filenames, metadata_filenames
))
assert np.array_equal(filenames, metadata_filenames)

# Check class distribution
class_counts = Counter(y.tolist())

print("\nNumber of classes:", len(class_counts))
print("Samples per class:")

for category, count in sorted(class_counts.items()):
    print(f"{category}: {count}")

assert len(class_counts) == 50
assert all(count == 40 for count in class_counts.values())

# Check official fold distribution
fold_counts = Counter(int(row["fold"]) for row in metadata)

print("\nOfficial ESC-50 fold distribution:")

for fold, count in sorted(fold_counts.items()):
    print(f"Fold {fold}: {count} samples")

assert fold_counts == {1: 400, 2: 400, 3: 400, 4: 400, 5: 400}

print("\n" + "=" * 55)
print("ALL VALIDATION CHECKS PASSED!")
print("=" * 55)
