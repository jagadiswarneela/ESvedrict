
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Load confusion matrix
cm_df = pd.read_csv(
    RESULTS / "yamnet_confusion_matrix.csv",
    index_col=0
)

cm = cm_df.to_numpy()
classes = cm_df.index.tolist()

# Find the most frequent classification errors
errors = []

for i, actual_class in enumerate(classes):
    for j, predicted_class in enumerate(classes):

        if i != j and cm[i, j] > 0:
            errors.append({
                "Actual Sound": actual_class,
                "Predicted Sound": predicted_class,
                "Misclassified Samples": int(cm[i, j])
            })

errors_df = pd.DataFrame(errors)

errors_df = errors_df.sort_values(
    by="Misclassified Samples",
    ascending=False
)

print("=" * 65)
print("TOP 15 YAMNET CLASSIFICATION ERRORS")
print("=" * 65)

print(errors_df.head(15).to_string(index=False))

# Save confusion error analysis
errors_df.to_csv(
    RESULTS / "yamnet_confusion_errors.csv",
    index=False
)

# Plot confusion matrix
plt.figure(figsize=(20, 17))

plt.imshow(cm, interpolation="nearest", aspect="auto")
plt.title("YAMNet Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(
    np.arange(len(classes)),
    classes,
    rotation=90,
    fontsize=8
)

plt.yticks(
    np.arange(len(classes)),
    classes,
    fontsize=8
)

plt.colorbar(label="Number of Samples")
plt.tight_layout()

plot_path = RESULTS / "yamnet_confusion_matrix.png"

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nConfusion matrix saved:", plot_path)
print("Error analysis saved:", RESULTS / "yamnet_confusion_errors.csv")

print("\nCONFUSION MATRIX ANALYSIS COMPLETED!")
