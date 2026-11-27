
import os
import numpy as np
import matplotlib.pyplot as plt


# =====================================
# 1. OUTPUT DIRECTORY
# =====================================

OUTPUT_DIR = "results_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================
# 2. OVERALL METRICS
# =====================================

models = ["AlexNet Baseline", "ELIM"]

metrics = {
    "Accuracy": [82.81, 82.24],
    "Macro Precision": [82.14, 77.20],
    "Macro Recall": [67.79, 68.67],
    "Macro F1-score": [72.13, 71.40]
}

x = np.arange(len(models))
width = 0.18

plt.figure(figsize=(11, 6))

for i, (metric, values) in enumerate(metrics.items()):
    offset = (i - 1.5) * width

    bars = plt.bar(
        x + offset,
        values,
        width,
        label=metric
    )

    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=8
    )

plt.ylabel("Percentage (%)")
plt.xlabel("Models")
plt.title("Overall Performance Comparison")
plt.xticks(x, models)
plt.ylim(0, 100)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "overall_comparison.png"),
    dpi=300
)

plt.close()


# =====================================
# 3. PER-CLASS F1-SCORE
# =====================================

classes = [
    "Neutral",
    "Happiness",
    "Surprise",
    "Sadness",
    "Anger",
    "Disgust",
    "Fear"
]

baseline_f1 = [
    84.48, 91.51, 85.98, 66.67, 75.70, 46.67, 53.90
]

elim_f1 = [
    84.00, 90.47, 86.01, 66.75, 77.04, 42.42, 53.15
]

x = np.arange(len(classes))
width = 0.36

plt.figure(figsize=(12, 6))

bars1 = plt.bar(
    x - width / 2,
    baseline_f1,
    width,
    label="AlexNet Baseline"
)

bars2 = plt.bar(
    x + width / 2,
    elim_f1,
    width,
    label="ELIM"
)

plt.bar_label(bars1, fmt="%.2f", padding=3, fontsize=8)
plt.bar_label(bars2, fmt="%.2f", padding=3, fontsize=8)

plt.ylabel("F1-score (%)")
plt.xlabel("Emotion Classes")
plt.title("Per-Class F1-score Comparison")
plt.xticks(x, classes)
plt.ylim(0, 105)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "per_class_f1_comparison.png"),
    dpi=300
)

plt.close()


print("COMPARISON CHARTS COMPLETED!")
print("Saved files:")
print(os.path.join(OUTPUT_DIR, "overall_comparison.png"))
print(os.path.join(OUTPUT_DIR, "per_class_f1_comparison.png"))
