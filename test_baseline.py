
import os
import torch
import numpy as np

from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from common.ferplus_dataset import FaceDataset_FERPlus
from common.baseline_network import AlexNetBaseline


# =====================================
# 1. CONFIGURATION
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_ROOT = "dataset/FERPlus/processed"
CSV_FILE = os.path.join(DATA_ROOT, "labels.csv")

# CHECKPOINT MOI - EPOCH 29
CHECKPOINT_PATH = os.path.join(
    "checkpoints_baseline_retrained",
    "best_model.pth"
)

BATCH_SIZE = 16
NUM_CLASSES = 7

CLASS_NAMES = [
    "Neutral",
    "Happiness",
    "Surprise",
    "Sadness",
    "Anger",
    "Disgust",
    "Fear"
]

print("Device:", DEVICE)


# =====================================
# 2. DATA TRANSFORMS
# =====================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])


# =====================================
# 3. LOAD PRIVATE TEST DATASET
# =====================================

test_dataset = FaceDataset_FERPlus(
    CSV_FILE,
    DATA_ROOT,
    transform=transform,
    usage="PrivateTest"
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("PrivateTest samples:", len(test_dataset))


# =====================================
# 4. LOAD MODEL AND CHECKPOINT
# =====================================

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

model = AlexNetBaseline(NUM_CLASSES).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model"])

print("\n========== CHECKPOINT INFO ==========")
print("Checkpoint loaded successfully!")
print("Best Epoch:", checkpoint["epoch"])
print("Best Validation Macro-F1:", checkpoint["macro_f1"])


# =====================================
# 5. EVALUATION
# =====================================

model.eval()

all_labels = []
all_predictions = []

with torch.no_grad():

    for batch in test_loader:

        images = batch["image"].to(DEVICE)
        labels = batch["exp"].to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())


# =====================================
# 6. CALCULATE METRICS
# =====================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)


# =====================================
# 7. CLASSIFICATION REPORT
# =====================================

print("\n========== BASELINE PRIVATE TEST RESULTS ==========")

print(f"Accuracy       : {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall   : {recall:.4f}")
print(f"Macro F1-score : {macro_f1:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0,
        digits=4
    )
)


# =====================================
# 8. CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES))
)

os.makedirs("results_baseline_retrained", exist_ok=True)

np.savetxt(
    "results_baseline_retrained/confusion_matrix.csv",
    cm,
    delimiter=",",
    fmt="%d"
)

print("\nConfusion Matrix:")
print(cm)

print("\nSaved confusion matrix:")
print("results_baseline_retrained/confusion_matrix.csv")


# =====================================
# 9. SAVE METRICS
# =====================================

with open(
    "results_baseline_retrained/test_metrics.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(f"Checkpoint Epoch: {checkpoint['epoch']}\n")
    f.write(f"Validation Macro-F1: {checkpoint['macro_f1']:.4f}\n")
    f.write(f"PrivateTest Accuracy: {accuracy:.4f}\n")
    f.write(f"PrivateTest Macro Precision: {precision:.4f}\n")
    f.write(f"PrivateTest Macro Recall: {recall:.4f}\n")
    f.write(f"PrivateTest Macro-F1: {macro_f1:.4f}\n")

print("\nMetrics saved successfully!")
print("\nBASELINE PRIVATE TEST COMPLETED!")
