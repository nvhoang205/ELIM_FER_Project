import pandas as pd

CSV_FILE = "results_wrong_predictions/prediction_analysis.csv"

df = pd.read_csv(CSV_FILE)

print("\n========== CLASS ERROR RATE ==========")

result = df.groupby("true_label").agg(
    Total=("image", "count"),
    ELIM_Wrong=("elim_wrong", "sum"),
    AlexNet_Wrong=("baseline_wrong", "sum")
)

result["ELIM_Error_Rate"] = (
    result["ELIM_Wrong"] / result["Total"] * 100
).round(2)

result["AlexNet_Error_Rate"] = (
    result["AlexNet_Wrong"] / result["Total"] * 100
).round(2)

print(result.to_string())

result.to_csv(
    "results_wrong_predictions/class_error_rate.csv",
    encoding="utf-8-sig"
)

print("\nSaved: results_wrong_predictions/class_error_rate.csv")