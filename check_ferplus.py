import csv
from pathlib import Path

folder = Path("dataset/FERPlus")

with open(folder / "fer2013.csv", encoding="utf-8-sig") as f:
    fer = list(csv.DictReader(f))

with open(folder / "fer2013new.csv", encoding="utf-8-sig") as f:
    ferplus = list(csv.DictReader(f))

print("Tong so dong FER2013:", len(fer))
print("Tong so dong FER+:", len(ferplus))

print("\nKIEM TRA TUNG DONG:")

errors = []

for i, (img, label) in enumerate(zip(fer, ferplus)):
    pixels = img["pixels"].strip()
    name = label["Image name"].strip()

    if len(pixels.split()) != 2304:
        errors.append((i, "Pixels khong du 2304 gia tri"))

    if name == "":
        continue

    if img["Usage"].strip() != label["Usage"].strip():
        errors.append((i, "Usage khong khop"))

print("So loi phat hien:", len(errors))

for error in errors[:10]:
    print(error)

print("\nKIEM TRA HOAN TAT")