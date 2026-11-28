
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports" / "audio_augmentation_ablation"

df = pd.read_csv(
    REPORT_DIR / "ablation_oof_predictions.csv"
)

metadata = pd.read_csv(
    ROOT / "data/raw/ESC-50-master/meta/esc50.csv"
)

class_mapping = (
    metadata[["target", "category"]]
    .drop_duplicates()
    .set_index("target")["category"]
    .to_dict()
)

results = []

for class_id, class_name in class_mapping.items():

    class_df = df[df["true_label"] == class_id]

    baseline_errors = (
        class_df["baseline_prediction"] != class_id
    ).sum()

    time_shift_errors = (
        class_df["time_shift_only_prediction"] != class_id
    ).sum()

    results.append({
        "class": class_name,
        "baseline_errors": baseline_errors,
        "time_shift_errors": time_shift_errors,
        "error_change": time_shift_errors - baseline_errors
    })

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "error_change"
)

comparison.to_csv(
    REPORT_DIR / "class_error_comparison.csv",
    index=False
)

print("\nTOP 10 CLASSES WITH FEWER ERRORS")
print(
    comparison.head(10).to_string(index=False)
)

print("\nTOP 10 CLASSES WITH MORE ERRORS")
print(
    comparison.tail(10).sort_values(
        "error_change", ascending=False
    ).to_string(index=False)
)

print("\nTOTAL ERROR COMPARISON")

print(
    "Baseline errors:",
    (df["baseline_prediction"] != df["true_label"]).sum()
)

print(
    "Time Shift errors:",
    (df["time_shift_only_prediction"] != df["true_label"]).sum()
)

print("\nSaved: class_error_comparison.csv")
