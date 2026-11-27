
import pandas as pd

CSV_FILE = "results_wrong_predictions/prediction_analysis.csv"

df = pd.read_csv(CSV_FILE)

models = {
    "ELIM": "elim_prediction",
    "AlexNet": "baseline_prediction"
}

for model_name, prediction_col in models.items():

    errors = df[
        df["true_label"] != df[prediction_col]
    ].copy()

    errors["error_pair"] = (
        errors["true_label"] +
        " -> " +
        errors[prediction_col]
    )

    print("\n================================")
    print(model_name)
    print("================================")

    print("\nSo luong du doan sai:", len(errors))

    print("\nCac cap cam xuc nham lan nhieu nhat:")

    print(
        errors["error_pair"]
        .value_counts()
        .head(15)
        .to_string()
    )

    print("\nSo loi theo cam xuc thuc te:")

    print(
        errors["true_label"]
        .value_counts()
        .to_string()
    )

# Lưu thống kê
output = []

for model_name, prediction_col in models.items():

    errors = df[
        df["true_label"] != df[prediction_col]
    ].copy()

    counts = (
        errors.groupby(["true_label", prediction_col])
        .size()
        .reset_index(name="count")
    )

    counts.insert(0, "model", model_name)

    output.append(counts)

result = pd.concat(output, ignore_index=True)

result.to_csv(
    "results_wrong_predictions/error_patterns.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDa luu error_patterns.csv")
