"""GhostSignal Machine Behaviour Profiling and Sensor Forensics."""

import numpy as np
import pandas as pd

SENSORS = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_6",
    "sensor_7", "sensor_8", "sensor_9", "sensor_11",
    "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_17", "sensor_20", "sensor_21"
]


def build_healthy_baseline(df):
    """Build robust sensor baselines from healthy historical observations."""
    missing = set(SENSORS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing sensors: {sorted(missing)}")

    values = df[SENSORS].apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()

    if len(values) < 10:
        raise ValueError("At least 10 valid baseline observations are required.")

    median = values.median()
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    scale = q3 - q1
    std = values.std()
    scale = scale.where(scale != 0, std)
    scale = scale.fillna(1e-9).replace(0, 1e-9)

    return {
        "median": median.to_dict(),
        "scale": scale.to_dict(),
        "observations": len(values),
        "sensors": SENSORS
    }


def analyze_sensor_behavior(df, baseline, threshold=3.5):
    """Calculate robust sensor deviations and explain abnormal windows."""
    missing = set(SENSORS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing sensors: {sorted(missing)}")

    values = df[SENSORS].apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)

    median = pd.Series(baseline["median"])
    scale = pd.Series(baseline["scale"]).fillna(1e-9).mask(lambda x: x == 0, 1e-9)

    deviations = ((values - median) / scale).abs()
    deviations = deviations.replace([np.inf, -np.inf], np.nan)

    sensor_summary = []
    for sensor in SENSORS:
        valid = deviations[sensor].dropna()
        score = float(valid.mean()) if len(valid) else 0.0
        sensor_summary.append({
            "sensor": sensor,
            "mean_deviation": round(score, 4),
            "max_deviation": round(float(valid.max()), 4) if len(valid) else 0.0,
            "abnormal_readings": int((valid > threshold).sum()),
            "abnormal_rate": round(float((valid > threshold).mean()), 4)
                if len(valid) else 0.0
        })

    sensor_summary.sort(
        key=lambda x: x["mean_deviation"], reverse=True
    )

    # Preserve individual sensor anomalies instead of diluting
    # a severe deviation by averaging across all sensors.
    row_scores = deviations.max(axis=1).fillna(0)
    abnormal = row_scores > threshold

    # Longest consecutive abnormal run
    groups = (abnormal != abnormal.shift()).cumsum()
    runs = abnormal.groupby(groups).sum()
    persistence = int(runs.max()) if len(runs) else 0

    score = float(row_scores.mean()) if len(row_scores) else 0.0
    risk = (
        "CRITICAL" if score >= threshold * 2
        else "WARNING" if score >= threshold
        else "NORMAL"
    )

    recommendations = []
    if abnormal.any():
        recommendations.append(
            "Inspect the sensors with the highest deviations."
        )
    if persistence >= 3:
        recommendations.append(
            "Investigate persistent abnormal behaviour across consecutive readings."
        )
    if not recommendations:
        recommendations.append(
            "Continue monitoring and compare future readings with the baseline."
        )

    return {
        "overall_deviation": round(score, 4),
        "risk_level": risk,
        "abnormal_readings": int(abnormal.sum()),
        "total_readings": len(df),
        "longest_abnormal_run": persistence,
        "top_sensors": sensor_summary[:5],
        "sensor_details": sensor_summary,
        "investigation_recommendations": recommendations
    }


def profile_from_training_data(path):
    """Build a baseline from FD001 training engines with RUL >= 80."""
    columns = (
        ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"]
        + [f"sensor_{i}" for i in range(1, 22)]
    )
    df = pd.read_csv(path, sep=r"\s+", header=None, names=columns)

    max_cycles = df.groupby("engine_id")["cycle"].transform("max")
    df["rul"] = max_cycles - df["cycle"]
    healthy = df[df["rul"] >= 80]

    return build_healthy_baseline(healthy)
