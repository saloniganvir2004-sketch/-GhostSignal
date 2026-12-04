import numpy as np
import pandas as pd

from backend.inference import GhostSignalInference

engine = GhostSignalInference()
result = engine.evaluate_fd001()

df = pd.DataFrame(result["results"])

df["rul_group"] = pd.cut(
    df["remaining_useful_life"],
    bins=[-np.inf, 10, 20, 30, 50, 80, 150, np.inf],
    labels=[
        "0-10",
        "11-20",
        "21-30",
        "31-50",
        "51-80",
        "81-150",
        "150+"
    ]
)

print("\nANOMALY SCORE BY REMAINING USEFUL LIFE")
print("=" * 65)

summary = df.groupby(
    "rul_group",
    observed=False
).agg(
    windows=("anomaly_score", "count"),
    mean_score=("anomaly_score", "mean"),
    median_score=("anomaly_score", "median"),
    max_score=("anomaly_score", "max"),
    detected_anomalies=("predicted_label", "sum")
)

print(summary.round(4))

print("\nSCORE CORRELATION WITH REMAINING USEFUL LIFE")

print(
    df["anomaly_score"].corr(
        df["remaining_useful_life"],
        method="spearman"
    )
)

print("\nSCORE DISTRIBUTION")
print(df["anomaly_score"].describe())

print("\nANALYSIS COMPLETED")
