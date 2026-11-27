
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from PIL import Image
from torch.utils.data import Dataset, DataLoader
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


# =====================================
# 1. CONFIGURATION
# =====================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = "dataset/FERPlus/processed"
CSV_FILE = os.path.join(DATA_ROOT, "labels.csv")

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0001

NUM_CLASSES = 7
LATENT_DIM = 512

OT_WEIGHT = 0.1
OT_EPSILON = 0.05
OT_ITERATIONS = 20

SAVE_DIR = "checkpoints_ferplus_ot"
os.makedirs(SAVE_DIR, exist_ok=True)

print("Device:", DEVICE)


# =====================================
# 2. OPTIMAL TRANSPORT LOSS
# =====================================

def sinkhorn_ot_loss(x, y, epsilon=OT_EPSILON,
                     iterations=OT_ITERATIONS):

    x = F.normalize(x, p=2, dim=1)
    y = F.normalize(y, p=2, dim=1)

    cost = torch.cdist(x, y, p=2).pow(2)

    n, m = cost.shape

    a = torch.full(
        (n,), 1.0 / n, device=x.device
    )

    b = torch.full(
        (m,), 1.0 / m, device=y.device
    )

    with torch.no_grad():

        kernel = torch.exp(
            -cost.detach() / epsilon
        ).clamp_min(1e-8)

        u = torch.ones_like(a)
        v = torch.ones_like(b)

        for _ in range(iterations):
            u = a / (kernel @ v).clamp_min(1e-8)
            v = b / (kernel.T @ u).clamp_min(1e-8)

        transport = (
            u.unsqueeze(1)
            * kernel
            * v.unsqueeze(0)
        )

    return torch.sum(transport.detach() * cost)


# =====================================
# 3. IMAGE TRANSFORMS
# =====================================

train_transform_1 = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])

train_transform_2 = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),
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


# =====================================
# 4. TWO-VIEW DATASET
# =====================================

class TwoViewFERPlus(Dataset):

    def __init__(self, base_dataset, transform_1,
                 transform_2):

        self.base_dataset = base_dataset
        self.transform_1 = transform_1
        self.transform_2 = transform_2

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):

        row = self.base_dataset.data.iloc[idx]

        image_path = os.path.join(
            self.base_dataset.root_dir,
            row["image"]
        )

        image = Image.open(image_path).convert("RGB")

        view_1 = self.transform_1(image)
        view_2 = self.transform_2(image)

        label = int(row["label"])

        return {
            "view1": view_1,
            "view2": view_2,
            "exp": label
        }


# =====================================
# 5. LOAD DATASET
# =====================================

base_train_dataset = FaceDataset_FERPlus(
    CSV_FILE,
    DATA_ROOT,
    transform=None,
    usage="Training"
)

train_dataset = TwoViewFERPlus(
    base_train_dataset,
    train_transform_1,
    train_transform_2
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


# =====================================
# 6. INITIALIZE MODEL
# =====================================

encoder = encoder_AL().to(DEVICE)

regressor = regressor_AL(
    LATENT_DIM
).to(DEVICE)

classifier = load_ERM_FC_Category(
    LATENT_DIM,
    NUM_CLASSES
).to(DEVICE)


# =====================================
# 7. LOSS AND OPTIMIZER
# =====================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    list(encoder.parameters())
    + list(regressor.parameters())
    + list(classifier.parameters()),
    lr=LEARNING_RATE
)


# =====================================
# 8. EVALUATION
# =====================================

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
        macro_f1,
        all_labels,
        all_predictions
    )


# =====================================
# 9. TRAINING WITH OT
# =====================================

best_macro_f1 = -1.0

for epoch in range(EPOCHS):

    encoder.train()
    regressor.train()
    classifier.train()

    total_loss = 0.0
    total_ce = 0.0
    total_ot = 0.0

    for batch in train_loader:

        view_1 = batch["view1"].to(DEVICE)
        view_2 = batch["view2"].to(DEVICE)

        labels = batch["exp"].to(DEVICE)

        optimizer.zero_grad()

        # First view
        features_1 = encoder(view_1)
        latent_1 = regressor(features_1)
        outputs_1 = classifier(latent_1, train=True)

        # Second view
        features_2 = encoder(view_2)
        latent_2 = regressor(features_2)
        outputs_2 = classifier(latent_2, train=True)

        # Classification loss
        loss_ce = (
            criterion(outputs_1, labels)
            + criterion(outputs_2, labels)
        ) / 2.0

        # Optimal Transport feature alignment
        loss_ot = sinkhorn_ot_loss(
            latent_1,
            latent_2
        )

        # Combined objective
        loss = loss_ce + OT_WEIGHT * loss_ot

        loss.backward()

        optimizer.step()

        total_loss += loss.item()
        total_ce += loss_ce.item()
        total_ot += loss_ot.item()

    train_loss = total_loss / len(train_loader)
    avg_ce = total_ce / len(train_loader)
    avg_ot = total_ot / len(train_loader)

    val_loss, accuracy, macro_f1, y_true, y_pred = evaluate()

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"CE: {avg_ce:.4f} "
        f"OT: {avg_ot:.4f} "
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
            "macro_f1": best_macro_f1,
            "ot_weight": OT_WEIGHT,
            "ot_epsilon": OT_EPSILON
        }, os.path.join(SAVE_DIR, "best_model_ot.pth"))

        print("Saved best OT model!")


# =====================================
# 10. FINAL RESULTS
# =====================================

print("\nOT TRAINING COMPLETED!")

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
