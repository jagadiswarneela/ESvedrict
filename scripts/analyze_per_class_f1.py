
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "reports" / "audio_augmentation_ablation"
    / "ablation_oof_predictions.csv"
)

OUTPUT_DIR = ROOT / "reports" / "audio_augmentation_ablation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD PREDICTIONS
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("PER-CLASS F1 ANALYSIS")
print("=" * 60)

print("Total recordings:", len(df))

# --------------------------------------------------
# 3. LOAD ESC-50 CLASS MAPPING
# --------------------------------------------------

metadata_files = list(ROOT.rglob("esc50.csv"))

metadata = None

for file in metadata_files:
    try:
        candidate = pd.read_csv(file)

        if {"target", "category"}.issubset(candidate.columns):
            metadata = candidate
            print("Class mapping found:", file)
            break
    except Exception:
        continue

if metadata is None:
    raise FileNotFoundError(
        "ESC-50 metadata file (esc50.csv) not found. "
        "Please check the dataset metadata directory."
    )

class_mapping = (
    metadata[["target", "category"]]
    .drop_duplicates()
    .set_index("target")["category"]
    .to_dict()
)

# --------------------------------------------------
# 4. EXPERIMENT VARIANTS
# --------------------------------------------------

variants = {
    "Baseline": "baseline_prediction",
    "Gain": "gain_only_prediction",
    "Time Shift": "time_shift_only_prediction",
    "Noise": "noise_only_prediction",
    "Combined": "combined_prediction",
}

y_true = df["true_label"]

class_ids = sorted(y_true.unique())

# --------------------------------------------------
# 5. CALCULATE PER-CLASS METRICS
# --------------------------------------------------

results = []

for class_id in class_ids:

    class_name = class_mapping.get(
        class_id, f"Unknown_{class_id}"
    )

    row = {
        "class_id": class_id,
        "class_name": class_name,
        "support": int((y_true == class_id).sum()),
    }

    for variant_name, prediction_column in variants.items():

        y_pred = df[prediction_column]

        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=[class_id],
                zero_division=0
            )
        )

        row[f"{variant_name}_precision"] = precision[0]
        row[f"{variant_name}_recall"] = recall[0]
        row[f"{variant_name}_f1"] = f1[0]

    results.append(row)

results_df = pd.DataFrame(results)

# --------------------------------------------------
# 6. CALCULATE IMPROVEMENT
# --------------------------------------------------

results_df["time_shift_delta"] = (
    results_df["Time Shift_f1"]
    - results_df["Baseline_f1"]
)

results_df["combined_delta"] = (
    results_df["Combined_f1"]
    - results_df["Baseline_f1"]
)

# --------------------------------------------------
# 7. SAVE REPORTS
# --------------------------------------------------

results_df.to_csv(
    OUTPUT_DIR / "per_class_f1_comparison.csv",
    index=False
)

top_improved = results_df.sort_values(
    "time_shift_delta", ascending=False
).head(10)

top_degraded = results_df.sort_values(
    "time_shift_delta", ascending=True
).head(10)

top_improved.to_csv(
    OUTPUT_DIR / "top_10_improved_classes.csv",
    index=False
)

top_degraded.to_csv(
    OUTPUT_DIR / "top_10_degraded_classes.csv",
    index=False
)

# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\nTOP 10 IMPROVED CLASSES")
print("-" * 60)

print(
    top_improved[
        ["class_name", "Baseline_f1",
         "Time Shift_f1", "time_shift_delta"]
    ].round(4).to_string(index=False)
)

print("\nTOP 10 DEGRADED CLASSES")
print("-" * 60)

print(
    top_degraded[
        ["class_name", "Baseline_f1",
         "Time Shift_f1", "time_shift_delta"]
    ].round(4).to_string(index=False)
)

# --------------------------------------------------
# 9. VISUALIZATION
# --------------------------------------------------

plot_df = results_df.sort_values(
    "time_shift_delta"
)

plt.figure(figsize=(12, 14))

plt.barh(
    plot_df["class_name"],
    plot_df["time_shift_delta"]
)

plt.axvline(0, linewidth=1)
plt.xlabel("Macro-F1 Change (Time Shift - Baseline)")
plt.ylabel("Environmental Sound Class")
plt.title("Per-Class Impact of Time Shift Augmentation")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "per_class_f1_comparison.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 10. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 60)
print("PER-CLASS ANALYSIS COMPLETED")
print("=" * 60)

print("Reports saved to:", OUTPUT_DIR)
print("Total classes analyzed:", len(results_df))
