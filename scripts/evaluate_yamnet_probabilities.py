
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Load out-of-fold probability data
probabilities = np.load(
    RESULTS / "yamnet_oof_probabilities.npy"
)

class_names = np.load(
    RESULTS / "yamnet_class_names.npy"
)

predictions = pd.read_csv(
    RESULTS / "yamnet_oof_confidence.csv"
)

y_true = predictions["actual_label"].to_numpy()

# Normalize probabilities BEFORE calculating metrics
row_sums = probabilities.sum(axis=1, keepdims=True)
probabilities = probabilities / row_sums

# Verify probability distributions
assert np.allclose(
    probabilities.sum(axis=1),
    1.0,
    atol=1e-10
)

# Convert actual labels into one-hot encoded format
class_to_index = {
    label: index
    for index, label in enumerate(class_names)
}

y_indices = np.array([
    class_to_index[label]
    for label in y_true
])

y_onehot = np.eye(len(class_names))[y_indices]

# Multiclass Brier score
brier_score = np.mean(
    np.sum((probabilities - y_onehot) ** 2, axis=1)
)

# Multiclass log loss
logloss = log_loss(
    y_true,
    probabilities,
    labels=class_names
)

print("=" * 65)
print("YAMNET PROBABILITY QUALITY EVALUATION")
print("=" * 65)

print("Probability matrix shape:", probabilities.shape)
print("Class count:", len(class_names))

print("\nPROBABILITY METRICS")
print("=" * 65)

print(f"Multiclass Brier Score: {brier_score:.6f}")
print(f"Multiclass Log Loss:    {logloss:.6f}")

print("\nInterpretation:")
print("Lower Brier Score is better.")
print("Lower Log Loss is better.")

# Save metrics
metrics = pd.DataFrame([
    {
        "Metric": "Multiclass Brier Score",
        "Value": brier_score
    },
    {
        "Metric": "Multiclass Log Loss",
        "Value": logloss
    }
])

output_path = RESULTS / "yamnet_probability_metrics.csv"
metrics.to_csv(output_path, index=False)

print("\nSaved:", output_path)
print("\nPROBABILITY EVALUATION COMPLETED!")
