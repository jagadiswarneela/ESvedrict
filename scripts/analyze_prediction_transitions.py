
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
    metadata.drop_duplicates("target")
    .set_index("target")["category"]
)

baseline_correct = (
    df["baseline_prediction"] == df["true_label"]
)

time_shift_correct = (
    df["time_shift_only_prediction"] == df["true_label"]
)

df["transition"] = "Both correct"

df.loc[
    ~baseline_correct & ~time_shift_correct,
    "transition"
] = "Both wrong"

df.loc[
    ~baseline_correct & time_shift_correct,
    "transition"
] = "Corrected by Time Shift"

df.loc[
    baseline_correct & ~time_shift_correct,
    "transition"
] = "Introduced by Time Shift"

print("\nPREDICTION TRANSITION SUMMARY")

print(
    df["transition"]
    .value_counts()
    .to_string()
)

summary = (
    df["transition"]
    .value_counts()
    .rename_axis("transition")
    .reset_index(name="recording_count")
)

summary.to_csv(
    REPORT_DIR / "prediction_transition_summary.csv",
    index=False
)

corrected = df[
    df["transition"] == "Corrected by Time Shift"
]

introduced = df[
    df["transition"] == "Introduced by Time Shift"
]

print("\nTOP 10 CLASSES WITH CORRECTED ERRORS")

print(
    corrected["true_label"]
    .map(class_mapping)
    .value_counts()
    .head(10)
    .to_string()
)

print("\nTOP 10 CLASSES WITH INTRODUCED ERRORS")

print(
    introduced["true_label"]
    .map(class_mapping)
    .value_counts()
    .head(10)
    .to_string()
)

print("\nSaved: prediction_transition_summary.csv")
