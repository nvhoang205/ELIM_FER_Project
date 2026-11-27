
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# 1. Cấu hình
# ==============================

CLASS_NAMES = [
    "Neutral",
    "Happiness",
    "Surprise",
    "Sadness",
    "Anger",
    "Disgust",
    "Fear"
]

ELIM_FILE = "results_ferplus/confusion_matrix.csv"
BASELINE_FILE = "results_baseline/confusion_matrix.csv"

OUTPUT_DIR = "results_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================
# 2. Đọc Confusion Matrix
# ==============================

elim_cm = pd.read_csv(ELIM_FILE, header=None).values
baseline_cm = pd.read_csv(BASELINE_FILE, header=None).values

# Kiểm tra kích thước
assert elim_cm.shape == (7, 7), "ELIM matrix khong hop le"
assert baseline_cm.shape == (7, 7), "Baseline matrix khong hop le"


# ==============================
# 3. Vẽ biểu đồ
# ==============================

def plot_matrix(cm, title, save_path):

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5
    )

    plt.title(title, fontsize=15)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Da luu:", save_path)


# ==============================
# 4. Vẽ ELIM
# ==============================

plot_matrix(
    elim_cm,
    "Confusion Matrix - ELIM",
    os.path.join(OUTPUT_DIR, "confusion_matrix_elim.png")
)


# ==============================
# 5. Vẽ AlexNet Baseline
# ==============================

plot_matrix(
    baseline_cm,
    "Confusion Matrix - AlexNet Baseline",
    os.path.join(OUTPUT_DIR, "confusion_matrix_baseline.png")
)


print("\nHOAN THANH VE CONFUSION MATRIX!")
