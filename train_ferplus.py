
import os
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from common.ferplus_dataset import FaceDataset_FERPlus
from common.elim_networks import (
    encoder_AL,
    regressor_AL,
    load_ERM_FC_Category
)


# ==============================
# 1. CAU HINH
# ==============================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = "dataset/FERPlus/processed"
CSV_FILE = os.path.join(DATA_ROOT, "labels.csv")

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0001

NUM_CLASSES = 7
LATENT_DIM = 512

SAVE_DIR = "checkpoints_ferplus"
os.makedirs(SAVE_DIR, exist_ok=True)

print("Device:", DEVICE)


# ==============================
# 2. TIEN XU LY ANH
# ==============================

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


# ==============================
# 3. LOAD DATASET
# ==============================

train_dataset = FaceDataset_FERPlus(
    CSV_FILE, DATA_ROOT,
    transform=train_transform,
    usage="Training"
)

val_dataset = FaceDataset_FERPlus(
    CSV_FILE, DATA_ROOT,
    transform=eval_transform,
    usage="PublicTest"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# ==============================
# 4. KHOI TAO MO HINH
# ==============================

encoder = encoder_AL().to(DEVICE)
regressor = regressor_AL(LATENT_DIM).to(DEVICE)

classifier = load_ERM_FC_Category(
    LATENT_DIM,
    NUM_CLASSES
).to(DEVICE)


# ==============================
# 5. LOSS VA OPTIMIZER
# ==============================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    list(encoder.parameters()) +
    list(regressor.parameters()) +
    list(classifier.parameters()),
    lr=LEARNING_RATE
)


# ==============================
# 6. DANH GIA
# ==============================

def evaluate():

    encoder.eval()
    regressor.eval()
    classifier.eval()

    all_labels = []
    all_predictions = []

    total_loss = 0.0

    with torch.no_grad():

        for batch in val_loader:

            images = batch["image"].to(DEVICE)
            labels = batch["exp"].to(DEVICE)

            features = encoder(images)
            latent = regressor(features)

            outputs = classifier(latent, train=True)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    accuracy = accuracy_score(
        all_labels, all_predictions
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
        macro_f1,
        all_labels,
        all_predictions
    )


# ==============================
# 7. TRAINING
# ==============================

best_macro_f1 = -1.0

for epoch in range(EPOCHS):

    encoder.train()
    regressor.train()
    classifier.train()

    total_loss = 0.0

    for batch in train_loader:

        images = batch["image"].to(DEVICE)
        labels = batch["exp"].to(DEVICE)

        optimizer.zero_grad()

        features = encoder(images)
        latent = regressor(features)

        outputs = classifier(latent, train=True)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)

    val_loss, accuracy, macro_f1, y_true, y_pred = evaluate()

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Accuracy: {accuracy:.4f} "
        f"Macro-F1: {macro_f1:.4f}"
    )

    if macro_f1 > best_macro_f1:

        best_macro_f1 = macro_f1

        torch.save({
            "epoch": epoch + 1,
            "encoder": encoder.state_dict(),
            "regressor": regressor.state_dict(),
            "classifier": classifier.state_dict(),
            "optimizer": optimizer.state_dict(),
            "macro_f1": best_macro_f1
        }, os.path.join(SAVE_DIR, "best_model.pth"))

        print("Da luu mo hinh tot nhat!")


# ==============================
# 8. KET QUA CUOI CUNG
# ==============================

print("\nHOAN THANH HUAN LUYEN!")

print("Best Macro-F1:", best_macro_f1)

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=[
        "Neutral",
        "Happiness",
        "Surprise",
        "Sadness",
        "Anger",
        "Disgust",
        "Fear"
    ],
    zero_division=0
))
