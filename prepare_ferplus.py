import csv
import shutil
from pathlib import Path
from PIL import Image

ROOT = Path("dataset/FERPlus")
OUTPUT = ROOT / "processed"

EMOTIONS = [
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear"
]

ALL_EMOTIONS = EMOTIONS + ["contempt", "unknown"]

SPLITS = ["Training", "PublicTest", "PrivateTest"]

with open(ROOT / "fer2013.csv", encoding="utf-8-sig") as f:
    fer = list(csv.DictReader(f))

with open(ROOT / "fer2013new.csv", encoding="utf-8-sig") as f:
    ferplus = list(csv.DictReader(f))

if len(fer) != len(ferplus):
    raise ValueError("Hai file CSV khong cung so dong!")

# Xoa ket qua cu de tao lai
if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

for split in SPLITS:
    (OUTPUT / split).mkdir(parents=True, exist_ok=True)

seen_names = set()

stats = {
    "empty_name": 0,
    "duplicate": 0,
    "no_face": 0,
    "invalid_label": 0,
    "contempt_unknown": 0,
    "invalid_pixels": 0,
    "saved": 0,
    "split": {s: 0 for s in SPLITS}
}

label_rows = []

for i, (img_row, label_row) in enumerate(zip(fer, ferplus)):

    name = label_row["Image name"].strip()
    usage = img_row["Usage"].strip()

    if not name:
        stats["empty_name"] += 1
        continue

    if name in seen_names:
        stats["duplicate"] += 1
        continue

    seen_names.add(name)

    votes = [int(label_row[e]) for e in ALL_EMOTIONS]
    nf = int(label_row["NF"])

    if nf == 10:
        stats["no_face"] += 1
        continue

    if usage not in SPLITS:
        continue

    max_votes = max(votes)

    if max_votes == 0 or votes.count(max_votes) != 1:
        stats["invalid_label"] += 1
        continue

    winning_index = votes.index(max_votes)

    if winning_index >= 7:
        stats["contempt_unknown"] += 1
        continue

    pixels = img_row["pixels"].split()

    if len(pixels) != 2304:
        stats["invalid_pixels"] += 1
        continue

    try:
        pixels = [int(x) for x in pixels]
    except ValueError:
        stats["invalid_pixels"] += 1
        continue

    image = Image.new("L", (48, 48))
    image.putdata(pixels)

    image.save(OUTPUT / usage / name)

    label = winning_index

    label_rows.append({
        "image": f"{usage}/{name}",
        "label": label,
        "emotion": EMOTIONS[label],
        "usage": usage
    })

    stats["saved"] += 1
    stats["split"][usage] += 1

with open(
    OUTPUT / "labels.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["image", "label", "emotion", "usage"]
    )

    writer.writeheader()
    writer.writerows(label_rows)

print("\n===== KET QUA FER+ SAU KHI SUA =====")
print("Tong mau ban dau:", len(fer))
print("Anh khong co ten:", stats["empty_name"])
print("Ten anh trung:", stats["duplicate"])
print("Anh khong co khuon mat:", stats["no_face"])
print("Nhan khong hop le:", stats["invalid_label"])
print("Contempt/Unknown chien thang:", stats["contempt_unknown"])
print("Pixels khong hop le:", stats["invalid_pixels"])
print("Tong anh da luu:", stats["saved"])

print("\nPHAN CHIA DU LIEU:")
for split, count in stats["split"].items():
    print(split, ":", count)

print("\nPHAN BO 7 LOP:")
for emotion in EMOTIONS:
    count = sum(1 for row in label_rows if row["emotion"] == emotion)
    print(emotion, ":", count)

print("\nDa tao du lieu tai:", OUTPUT)