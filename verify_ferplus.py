import csv
from pathlib import Path
from PIL import Image
from collections import Counter

ROOT = Path("dataset/FERPlus/processed")
LABEL_FILE = ROOT / "labels.csv"

with open(LABEL_FILE, encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

missing_images = []
wrong_size = []
invalid_labels = []
invalid_paths = []

label_counts = Counter()
split_counts = Counter()

for row in rows:
    image_path = ROOT / row["image"]

    try:
        label = int(row["label"])
    except ValueError:
        invalid_labels.append(row["image"])
        continue

    if label < 0 or label > 6:
        invalid_labels.append(row["image"])
        continue

    label_counts[label] += 1
    split_counts[row["usage"]] += 1

    if not image_path.exists():
        missing_images.append(str(image_path))
        continue

    try:
        with Image.open(image_path) as img:
            if img.size != (48, 48):
                wrong_size.append(
                    (str(image_path), img.size)
                )
    except Exception:
        invalid_paths.append(str(image_path))

print("\n===== KIEM TRA DU LIEU FER+ =====")
print("Tong so dong labels.csv:", len(rows))
print("Anh bi thieu:", len(missing_images))
print("Anh sai kich thuoc:", len(wrong_size))
print("Anh khong doc duoc:", len(invalid_paths))
print("Nhan khong hop le:", len(invalid_labels))

print("\nPHAN CHIA TAP DU LIEU:")
for split, count in split_counts.items():
    print(split, ":", count)

print("\nPHAN BO 7 LOP:")
for label in range(7):
    print(label, ":", label_counts[label])

print("\n===== KET LUAN =====")

if not (
    missing_images
    or wrong_size
    or invalid_paths
    or invalid_labels
):
    print("DU LIEU HOP LE!")
else:
    print("DU LIEU CAN KIEM TRA LAI!")