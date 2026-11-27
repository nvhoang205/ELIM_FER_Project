
import os
import pandas as pd

CSV_FILE = "results_wrong_predictions/prediction_analysis.csv"

df = pd.read_csv(CSV_FILE)

# 15 ảnh cần kiểm tra
selected_images = [
    "fer0033408.png",
    "fer0035576.png",
    "fer0033188.png",
    "fer0033852.png",
    "fer0033389.png",

    "fer0035013.png",
    "fer0034041.png",
    "fer0033037.png",
    "fer0032600.png",
    "fer0034843.png",

    "fer0034238.png",
    "fer0034330.png",
    "fer0035695.png",
    "fer0033969.png",
    "fer0034867.png"
]

# Lấy tên file từ cột image
df["filename"] = df["image"].apply(
    lambda x: os.path.basename(str(x))
)

results = df[df["filename"].isin(selected_images)].copy()

results["expected_group"] = ""

results.loc[
    (results["elim_wrong"] == True) &
    (results["baseline_wrong"] == True),
    "expected_group"
] = "Both wrong"

results.loc[
    (results["elim_wrong"] == True) &
    (results["baseline_wrong"] == False),
    "expected_group"
] = "Only ELIM wrong"

results.loc[
    (results["elim_wrong"] == False) &
    (results["baseline_wrong"] == True),
    "expected_group"
] = "Only AlexNet wrong"

print("\n========== KIEM TRA 15 ANH ==========")

for image in selected_images:

    row = results[results["filename"] == image]

    if row.empty:
        print(f"\n[THIEU] {image}")
        continue

    r = row.iloc[0]

    print("\nImage:", image)
    print("True label:", r["true_label"])
    print(
        "ELIM:",
        r["elim_prediction"],
        f'({r["elim_confidence"]:.4f})'
    )
    print(
        "AlexNet:",
        r["baseline_prediction"],
        f'({r["baseline_confidence"]:.4f})'
    )
    print("Group:", r["expected_group"])

print("\n========== SUMMARY ==========")
print("So anh tim thay:", len(results))
print("So anh can kiem tra:", len(selected_images))

print("\nPhan loai:")
print(results["expected_group"].value_counts())

# Lưu kết quả đối chiếu
os.makedirs("results_wrong_predictions", exist_ok=True)

results.to_csv(
    "results_wrong_predictions/verified_samples.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDa luu: results_wrong_predictions/verified_samples.csv")
