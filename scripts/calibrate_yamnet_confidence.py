
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

INPUT = RESULTS / "yamnet_oof_confidence.csv"

df = pd.read_csv(INPUT)

confidence = df["confidence"].to_numpy()
correct = df["correct"].astype(bool).to_numpy()

# Divide predictions into 10 confidence groups
edges = np.linspace(0, 1, 11)

df["confidence_bin"] = pd.cut(
    confidence,
    bins=edges,
    include_lowest=True
)

# Calculate accuracy and mean confidence per group
calibration = (
    df.groupby("confidence_bin", observed=True)
    .agg(
        samples=("correct", "count"),
        accuracy=("correct", "mean"),
        mean_confidence=("confidence", "mean")
    )
    .reset_index()
)

calibration["gap"] = abs(
    calibration["accuracy"] -
    calibration["mean_confidence"]
)

# Expected and maximum calibration error
weights = calibration["samples"] / len(df)

ece = np.sum(weights * calibration["gap"])
mce = calibration["gap"].max()

print("=" * 65)
print("YAMNET CONFIDENCE CALIBRATION")
print("=" * 65)

print("\nCalibration by confidence group:")
print(calibration.to_string(index=False))

print("\n" + "=" * 65)
print("CALIBRATION METRICS")
print("=" * 65)

print(f"Expected Calibration Error (ECE): {ece:.4f}")
print(f"Maximum Calibration Error (MCE): {mce:.4f}")

# Save calibration table
csv_path = RESULTS / "yamnet_calibration_report.csv"
calibration.to_csv(csv_path, index=False)

# Reliability diagram
plt.figure(figsize=(8, 6))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration"
)

plt.plot(
    calibration["mean_confidence"],
    calibration["accuracy"],
    marker="o",
    label="YAMNet Logistic Regression"
)

plt.xlabel("Mean predicted confidence")
plt.ylabel("Actual accuracy")
plt.title("YAMNet Confidence Reliability Diagram")
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.grid(True)
plt.legend()
plt.tight_layout()

chart_path = RESULTS / "yamnet_reliability_diagram.png"
plt.savefig(chart_path, dpi=300)
plt.close()

print("\nSaved:", csv_path)
print("Saved:", chart_path)

print("\nCALIBRATION TEST COMPLETED!")
