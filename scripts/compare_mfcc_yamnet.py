
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MFCC_RESULTS = ROOT / "reports"

RESULTS.mkdir(exist_ok=True)

# Load experiment results
mfcc = pd.read_csv(MFCC_RESULTS / "model_comparison.csv")
yamnet = pd.read_csv(RESULTS / "yamnet_model_comparison.csv")

# Select best models using Macro F1
best_mfcc = mfcc.loc[mfcc["macro_f1_mean"].idxmax()]
best_yamnet = yamnet.loc[yamnet["Macro F1 Mean"].idxmax()]

# Build comparison
comparison = pd.DataFrame([
    {
        "Approach": "MFCC",
        "Best Model": best_mfcc["model"],
        "Accuracy": best_mfcc["accuracy_mean"],
        "Macro Precision": best_mfcc["macro_precision_mean"],
        "Macro Recall": best_mfcc["macro_recall_mean"],
        "Macro F1": best_mfcc["macro_f1_mean"],
    },
    {
        "Approach": "YAMNet",
        "Best Model": best_yamnet["Model"],
        "Accuracy": best_yamnet["Accuracy Mean"],
        "Macro Precision": best_yamnet["Macro Precision Mean"],
        "Macro Recall": best_yamnet["Macro Recall Mean"],
        "Macro F1": best_yamnet["Macro F1 Mean"],
    }
])

# Save comparison CSV
csv_path = RESULTS / "mfcc_vs_yamnet_comparison.csv"
comparison.to_csv(csv_path, index=False)

print("\nMFCC VS YAMNET COMPARISON")
print("=" * 75)
print(comparison.to_string(index=False))
print("\nSaved:", csv_path)

# Accuracy chart
plt.figure(figsize=(8, 5))
plt.bar(comparison["Approach"], comparison["Accuracy"] * 100)
plt.ylabel("Accuracy (%)")
plt.xlabel("Feature Extraction Approach")
plt.title("MFCC vs YAMNet - ESC-50 Classification")
plt.ylim(0, 100)
plt.tight_layout()

chart_path = RESULTS / "mfcc_vs_yamnet_accuracy.png"
plt.savefig(chart_path, dpi=300)
plt.close()

print("Saved:", chart_path)
print("\nCOMPARISON COMPLETED SUCCESSFULLY!")
