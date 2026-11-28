
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports" / "audio_augmentation_ablation"

INPUT = REPORT_DIR / "ablation_oof_predictions.csv"

df = pd.read_csv(INPUT)

# Load ESC-50 class names
metadata = pd.read_csv(
    ROOT / "data/raw/ESC-50-master/meta/esc50.csv"
)

class_mapping = (
    metadata[["target", "category"]]
    .drop_duplicates()
    .set_index("target")["category"]
    .to_dict()
)

classes = sorted(class_mapping.keys())
class_names = [class_mapping[c] for c in classes]

y_true = df["true_label"]

variants = {
    "Baseline": "baseline_prediction",
    "Time Shift": "time_shift_only_prediction"
}

print("=" * 60)
print("CONFUSION MATRIX ANALYSIS")
print("=" * 60)

all_confusions = {}

for name, column in variants.items():

    y_pred = df[column]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=classes,
        normalize="true"
    )

    all_confusions[name] = cm

    # Save normalized confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    )

    cm_df.to_csv(
        REPORT_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.csv"
    )

    # Identify most frequent misclassifications
    raw_cm = confusion_matrix(
        y_true,
        y_pred,
        labels=classes
    )

    errors = []

    for i in range(len(classes)):
        for j in range(len(classes)):

            if i != j and raw_cm[i, j] > 0:

                errors.append({
                    "actual_class": class_names[i],
                    "predicted_class": class_names[j],
                    "count": raw_cm[i, j]
                })

    errors_df = pd.DataFrame(errors)

    errors_df = errors_df.sort_values(
        "count", ascending=False
    )

    errors_df.to_csv(
        REPORT_DIR /
        f"{name.lower().replace(' ', '_')}_top_errors.csv",
        index=False
    )

    print(f"\n{name} - TOP 10 MISCLASSIFICATIONS")
    print(errors_df.head(10).to_string(index=False))

    # Plot normalized confusion matrix
    plt.figure(figsize=(22, 20))

    plt.imshow(cm, interpolation="nearest", aspect="auto")
    plt.colorbar(label="Normalized frequency")

    plt.xticks(
        range(len(classes)),
        class_names,
        rotation=90,
        fontsize=6
    )

    plt.yticks(
        range(len(classes)),
        class_names,
        fontsize=6
    )

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.title(f"{name} - Normalized Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR /
        f"{name.lower().replace(' ', '_')}_confusion_matrix.png",
        dpi=250
    )

    plt.close()

print("\nCONFUSION MATRIX ANALYSIS COMPLETED")
print("Reports saved to:", REPORT_DIR)
