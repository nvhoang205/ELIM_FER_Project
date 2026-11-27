
import pandas as pd

CSV_FILE = "dataset/FERPlus/processed/labels.csv"

df = pd.read_csv(CSV_FILE)

class_names = {
    0: "Neutral",
    1: "Happiness",
    2: "Surprise",
    3: "Sadness",
    4: "Anger",
    5: "Disgust",
    6: "Fear"
}

print("\n========== TRAINING DISTRIBUTION ==========")

for usage in ["Training", "PublicTest", "PrivateTest"]:

    subset = df[df["usage"] == usage]

    print(f"\n{usage}: {len(subset)} samples")

    counts = subset["label"].value_counts().sort_index()

    for label, count in counts.items():

        print(
            f"{class_names[int(label)]:12s}: "
            f"{count:6d}"
        )
