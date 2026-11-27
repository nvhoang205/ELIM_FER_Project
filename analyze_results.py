import pandas as pd

# Kết quả tổng thể trên PrivateTest
data = {
    "Metric": [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1-score"
    ],
    "AlexNet Baseline (%)": [
        82.81, 82.14, 67.79, 72.13
    ],
    "ELIM (%)": [
        82.24, 77.20, 68.67, 71.40
    ]
}

df = pd.DataFrame(data)

df["Difference (Baseline - ELIM)"] = (
    df["AlexNet Baseline (%)"] - df["ELIM (%)"]
)

print("========== OVERALL MODEL COMPARISON ==========")
print(df.to_string(index=False))

print("\n========== PER-CLASS F1-SCORE COMPARISON ==========")

class_data = {
    "Emotion": [
        "Neutral", "Happiness", "Surprise",
        "Sadness", "Anger", "Disgust", "Fear"
    ],
    "AlexNet Baseline (%)": [
        84.48, 91.51, 85.98, 66.67, 75.70, 46.67, 53.90
    ],
    "ELIM (%)": [
        84.00, 90.47, 86.01, 66.75, 77.04, 42.42, 53.15
    ]
}

class_df = pd.DataFrame(class_data)

class_df["Difference (Baseline - ELIM)"] = (
    class_df["AlexNet Baseline (%)"] - class_df["ELIM (%)"]
)

print(class_df.to_string(index=False))

df.to_csv(
    "results_comparison/overall_metrics.csv",
    index=False
)

class_df.to_csv(
    "results_comparison/per_class_metrics.csv",
    index=False
)

print("\nSaved comparison tables successfully!")