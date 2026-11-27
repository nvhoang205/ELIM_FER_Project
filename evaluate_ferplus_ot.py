
import os
import torch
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
from common.elim_networks import (
    encoder_AL,
    regressor_AL,
    load_ERM_FC_Category
)

# =====================================
# 1. Cau hinh
# =====================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = "dataset/FERPlus/processed"
CSV_FILE = os.path.join(DATA_ROOT, "labels.csv")
CHECKPOINT_PATH = "checkpoints_ferplus_ot/best_model_ot.pth"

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
# 2. Transform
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
# 3. Load PrivateTest
# =====================================

test_dataset = FaceDataset_FERPlus(
    csv_file=CSV_FILE,
    root_dir=DATA_ROOT,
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
# 4. Khoi tao mo hinh
# =====================================

encoder = encoder_AL().to(DEVICE)
regressor = regressor_AL(512).to(DEVICE)
classifier = load_ERM_FC_Category(512, NUM_CLASSES).to(DEVICE)

# =====================================
# 5. Nap checkpoint
# =====================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

encoder.load_state_dict(checkpoint["encoder"])
regressor.load_state_dict(checkpoint["regressor"])
classifier.load_state_dict(checkpoint["classifier"])

print("Loaded checkpoint epoch:", checkpoint["epoch"])
print("Checkpoint Macro-F1:", checkpoint["macro_f1"])

encoder.eval()
regressor.eval()
classifier.eval()

# =====================================
# 6. Danh gia
# =====================================

y_true = []
y_pred = []

with torch.no_grad():

    for batch in test_loader:

        images = batch["image"].to(DEVICE)
        labels = batch["exp"].to(DEVICE)

        features = encoder(images)
        latent = regressor(features)

        outputs = classifier(latent, train=True)

        predictions = torch.argmax(outputs, dim=1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predictions.cpu().numpy())

# =====================================
# 7. Tinh metrics
# =====================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_true, y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true, y_pred,
    average="macro",
    zero_division=0
)

print("\n========== PRIVATE TEST RESULTS ==========")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"Macro-F1 : {macro_f1:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
))

# =====================================
# 8. Confusion Matrix
# =====================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# =====================================
# 9. Luu ket qua
# =====================================

os.makedirs("results_ferplus_ot", exist_ok=True)

import numpy as np

np.savetxt(
    "results_ferplus_ot/confusion_matrix.csv",
    cm,
    delimiter=",",
    fmt="%d"
)

print("\nDa luu Confusion Matrix.")
print("EVALUATION HOAN THANH!")

