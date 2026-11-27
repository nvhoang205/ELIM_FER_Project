
import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.metrics import accuracy_score, f1_score

from common.ferplus_dataset import FaceDataset_FERPlus
from common.baseline_network import AlexNetBaseline


# =================================
# 1. CONFIGURATION
# =================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_ROOT = "dataset/FERPlus/processed"
CSV_FILE = os.path.join(DATA_ROOT, "labels.csv")

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0001
NUM_CLASSES = 7

SAVE_DIR = "checkpoints_baseline_retrained"
os.makedirs(SAVE_DIR, exist_ok=True)

CHECKPOINT_PATH = os.path.join(
    SAVE_DIR, "best_model.pth"
)

HISTORY_PATH = os.path.join(
    SAVE_DIR, "training_history.csv"
)

# Không ghi đè checkpoint cũ ngoài ý muốn
if os.path.exists(CHECKPOINT_PATH):
    raise FileExistsError(
        "Checkpoint Baseline da ton tai! "
        "Hay doi ten hoac sao luu checkpoint cu truoc khi train."
    )

print("Device:", DEVICE)


# =================================
# 2. TRANSFORMS
# =================================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])


# =================================
# 3. DATASET
# =================================

train_dataset = FaceDataset_FERPlus(
    CSV_FILE,
    DATA_ROOT,
    transform=train_transform,
    usage="Training"
)

val_dataset = FaceDataset_FERPlus(
    CSV_FILE,
    DATA_ROOT,
    transform=eval_transform,
    usage="PublicTest"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# =================================
# 4. MODEL
# =================================

model = AlexNetBaseline(NUM_CLASSES).to(DEVICE)

print(
    "Total parameters:",
    sum(p.numel() for p in model.parameters())
)


# =================================
# 5. LOSS AND OPTIMIZER
# =================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =================================
# 6. EVALUATION
# =================================

def evaluate():

    model.eval()

    all_labels = []
    all_predictions = []

    total_loss = 0.0

    with torch.no_grad():

        for batch in val_loader:

            images = batch["image"].to(DEVICE)
            labels = batch["exp"].to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        total_loss / len(val_loader),
        accuracy,
        macro_f1
    )


# =================================
# 7. TRAINING
# =================================

best_macro_f1 = -1.0
history = []

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for batch in train_loader:

        images = batch["image"].to(DEVICE)
        labels = batch["exp"].to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)

    val_loss, accuracy, macro_f1 = evaluate()

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Accuracy: {accuracy:.4f} "
        f"Macro-F1: {macro_f1:.4f}",
        flush=True
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })

    # Lưu lịch sử sau mỗi epoch
    with open(
        HISTORY_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "accuracy",
                "macro_f1"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    # Lưu checkpoint tốt nhất
    if macro_f1 > best_macro_f1:

        best_macro_f1 = macro_f1

        torch.save({
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "macro_f1": best_macro_f1
        }, CHECKPOINT_PATH)

        print(
            "Da luu baseline tot nhat!",
            "Epoch:", epoch + 1,
            "Macro-F1:", round(best_macro_f1, 4)
        )


# =================================
# 8. COMPLETED
# =================================

print("\nHOAN THANH BASELINE!")
print("Best Macro-F1:", best_macro_f1)
print("Checkpoint:", CHECKPOINT_PATH)
print("Training history:", HISTORY_PATH)
