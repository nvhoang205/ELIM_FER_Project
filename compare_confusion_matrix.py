import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

CLASS_NAMES = [
    "Neutral", "Happiness", "Surprise",
    "Sadness", "Anger", "Disgust", "Fear"
]

OUTPUT_DIR = "results_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

baseline_cm = np.loadtxt(
    "results_baseline_retrained/confusion_matrix.csv",
    delimiter=","
)

elim_cm = np.array([
    [1029, 14, 11, 88, 21, 1, 2],
    [69, 778, 24, 15, 21, 1, 1],
    [32, 2, 375, 3, 5, 0, 4],
    [105, 7, 4, 278, 24, 1, 5],
    [37, 10, 7, 11, 250, 1, 0],
    [5, 0, 1, 2, 6, 7, 1],
    [7, 0, 29, 12, 6, 0, 38]
])

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for ax, cm, title in zip(
    axes,
    [baseline_cm, elim_cm],
    ["AlexNet Baseline", "ELIM"]
):
    sns.heatmap(
        cm.astype(int),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

plt.suptitle("Confusion Matrix Comparison")
plt.tight_layout()

output_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix_comparison.png"
)

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("CONFUSION MATRIX COMPARISON COMPLETED!")
print("Saved:", output_path)