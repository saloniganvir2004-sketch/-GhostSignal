import numpy as np
import pandas as pd

from backend.intelligence import (
    SENSORS,
    build_healthy_baseline,
    analyze_sensor_behavior
)


def test_baseline_and_sensor_forensics():
    rng = np.random.default_rng(42)
    data = pd.DataFrame(
        rng.normal(100, 2, size=(100, len(SENSORS))),
        columns=SENSORS
    )

    baseline = build_healthy_baseline(data)
    assert baseline["observations"] == 100

    abnormal = data.iloc[:20].copy()
    abnormal["sensor_7"] += 100

    result = analyze_sensor_behavior(abnormal, baseline)

    assert result["risk_level"] in ["NORMAL", "WARNING", "CRITICAL"]
    assert result["top_sensors"][0]["sensor"] == "sensor_7"
    assert result["total_readings"] == 20
    assert "investigation_recommendations" in result


def test_persistent_anomaly_detection():
    data = pd.DataFrame(
        np.ones((20, len(SENSORS))) * 100,
        columns=SENSORS
    )
    baseline = {
        "median": {s: 100 for s in SENSORS},
        "scale": {s: 1 for s in SENSORS},
        "observations": 100,
        "sensors": SENSORS
    }
    data.loc[5:12, "sensor_7"] = 120

    result = analyze_sensor_behavior(data, baseline)
    assert result["longest_abnormal_run"] >= 3
