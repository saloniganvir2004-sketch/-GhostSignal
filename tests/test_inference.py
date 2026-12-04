import numpy as np
from backend.inference import GhostSignalInference

def test_fd001_real_data_inference():
    engine = GhostSignalInference()
    result = engine.evaluate_fd001()

    assert result["total_engines"] == 100
    assert result["total_windows"] > 0
    assert result["anomaly_count"] + result["normal_count"] == result["total_windows"]

    scores = [item["anomaly_score"] for item in result["results"]]
    assert np.isfinite(scores).all()

    labels = [item["actual_label"] for item in result["results"]]
    assert set(labels).issubset({0, 1})
