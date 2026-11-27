
import os
import shutil
import torch
import numpy as np
import pandas as pd

from torch.utils.data import DataLoader
from torchvision import transforms

from common.ferplus_dataset import FaceDataset_FERPlus
from common.elim_networks import (
    encoder_AL,
    regressor_AL,
    load_ERM_FC_Category
)
from common.baseline_network import AlexNetBaseline

# =====================================
# 1. CONFIGURATION
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_ROOT = "dataset/FERPlus/processed"
CSV_FILE = os.path.join(DATA_ROOT, "labels.csv")

ELIM_CHECKPOINT = "checkpoints_ferplus/best_model.pth"
BASELINE_CHECKPOINT = "checkpoints_baseline_retrained/best_model.pth"

BATCH_SIZE = 16
NUM_CLASSES = 7

OUTPUT_DIR = "results_wrong_predictions"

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
# 2. TRANSFORM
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
# 3. LOAD DATASET
# =====================================

dataset = FaceDataset_FERPlus(
    CSV_FILE,
    DATA_ROOT,
    transform=transform,
    usage="PrivateTest"
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("PrivateTest samples:", len(dataset))


# =====================================
# 4. LOAD ELIM
# =====================================

encoder = encoder_AL().to(DEVICE)
regressor = regressor_AL(512).to(DEVICE)
classifier = load_ERM_FC_Category(
    512, NUM_CLASSES
).to(DEVICE)

elim_checkpoint = torch.load(
    ELIM_CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

encoder.load_state_dict(elim_checkpoint["encoder"])
regressor.load_state_dict(elim_checkpoint["regressor"])
classifier.load_state_dict(elim_checkpoint["classifier"])

encoder.eval()
regressor.eval()
classifier.eval()

print("Loaded ELIM checkpoint:",
      elim_checkpoint["epoch"])


# =====================================
# 5. LOAD ALEXNET BASELINE
# =====================================

baseline = AlexNetBaseline(NUM_CLASSES).to(DEVICE)

baseline_checkpoint = torch.load(
    BASELINE_CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

baseline.load_state_dict(
    baseline_checkpoint["model"]
)

baseline.eval()
print("\n========== BASELINE CHECKPOINT INFO ==========")
print("Checkpoint epoch:", baseline_checkpoint["epoch"])
print("Checkpoint Macro-F1:", baseline_checkpoint["macro_f1"])
print("Model training mode:", baseline.training)
print("Feature weight mean:", baseline.features[0].weight.mean().item())
print("Feature weight std:", baseline.features[0].weight.std().item())
print("\n========== BASELINE CHECKPOINT INFO ==========")

print("Checkpoint epoch:", baseline_checkpoint["epoch"])
print("Checkpoint Macro-F1:", baseline_checkpoint["macro_f1"])

print("Model training mode:", baseline.training)

print(
    "Feature weight mean:",
    baseline.features[0].weight.mean().item()
)

print(
    "Feature weight std:",
    baseline.features[0].weight.std().item()
)

print("Loaded Baseline checkpoint:",
      baseline_checkpoint["epoch"])


# ====================================
# 6. CREATE CLEAN OUTPUT FOLDERS
# ====================================

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

ELIM_DIR = os.path.join(OUTPUT_DIR, "ELIM")
BASELINE_DIR = os.path.join(OUTPUT_DIR, "AlexNet")

os.makedirs(ELIM_DIR, exist_ok=True)
os.makedirs(BASELINE_DIR, exist_ok=True)

# =====================================
# 7. PREDICTION
# =====================================

records = []

with torch.no_grad():

    for batch_index, batch in enumerate(loader):

        images = batch["image"].to(DEVICE)
        labels = batch["exp"].to(DEVICE)

        # ----- ELIM -----

        features = encoder(images)
        latent = regressor(features)

        elim_outputs = classifier(
            latent,
            train=False
        )

        elim_probs = torch.softmax(
            elim_outputs,
            dim=1
        )

        elim_conf, elim_preds = torch.max(
            elim_probs,
            dim=1
        )

        # ----- ALEXNET -----

        baseline_outputs = baseline(images)

        baseline_probs = torch.softmax(
            baseline_outputs,
            dim=1
        )

        baseline_conf, baseline_preds = torch.max(
            baseline_probs,
            dim=1
        )

        # ----- SAVE RESULTS -----

        start_index = batch_index * BATCH_SIZE

        for i in range(len(labels)):

            data_index = start_index + i

            row = dataset.data.iloc[data_index]

            image_name = str(row["image"])

            true_label = int(labels[i].item())

            elim_pred = int(elim_preds[i].item())
            baseline_pred = int(baseline_preds[i].item())

            elim_wrong = elim_pred != true_label
            baseline_wrong = baseline_pred != true_label

            source_path = os.path.join(
                DATA_ROOT,
                image_name
            )

            record = {
                "image": image_name,
                "true_label": CLASS_NAMES[true_label],

                "elim_prediction": CLASS_NAMES[elim_pred],
                "elim_confidence": float(elim_conf[i].item()),
                "elim_wrong": elim_wrong,

                "baseline_prediction": CLASS_NAMES[baseline_pred],
                "baseline_confidence": float(baseline_conf[i].item()),
                "baseline_wrong": baseline_wrong
            }

            records.append(record)

            # Save ELIM incorrect predictions
            if elim_wrong:

                destination = os.path.join(
                    ELIM_DIR,
                    image_name
                )

                os.makedirs(
                    os.path.dirname(destination),
                    exist_ok=True
                )

                shutil.copy2(
                    source_path,
                    destination
                )

            # Save Baseline incorrect predictions
            if baseline_wrong:

                destination = os.path.join(
                    BASELINE_DIR,
                    image_name
                )

                os.makedirs(
                    os.path.dirname(destination),
                    exist_ok=True
                )

                shutil.copy2(
                    source_path,
                    destination
                )

        print(
            f"Processed batch {batch_index + 1}/"
            f"{len(loader)}"
        )


# =====================================
# 8. SAVE CSV
# =====================================

results = pd.DataFrame(records)

os.makedirs(OUTPUT_DIR, exist_ok=True)

results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "prediction_analysis.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 9. SUMMARY
# =====================================

elim_errors = int(results["elim_wrong"].sum())

baseline_errors = int(
    results["baseline_wrong"].sum()
)

both_wrong = int(
    (
        results["elim_wrong"] &
        results["baseline_wrong"]
    ).sum()
)

elim_only_wrong = int(
    (
        results["elim_wrong"] &
        ~results["baseline_wrong"]
    ).sum()
)

baseline_only_wrong = int(
    (
        ~results["elim_wrong"] &
        results["baseline_wrong"]
    ).sum()
)

print("\n========== WRONG PREDICTION SUMMARY ==========")

print("Total samples:", len(results))

print("ELIM wrong:", elim_errors)
print("AlexNet wrong:", baseline_errors)

print("Both models wrong:", both_wrong)
print("Only ELIM wrong:", elim_only_wrong)
print("Only AlexNet wrong:", baseline_only_wrong)

print("\nSaved results to:", OUTPUT_DIR)

print("\nWRONG PREDICTION ANALYSIS COMPLETED!")
