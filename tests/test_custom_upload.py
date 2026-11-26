from pathlib import Path
from fastapi.testclient import TestClient
from backend.api import app
import pandas as pd
import io

BASE = Path(__file__).resolve().parent.parent

def test_custom_csv_upload():
    columns = (
        ["engine_id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    df = pd.read_csv(
        BASE / "data/CMAPSSData/train_FD001.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

    sample = df[df.engine_id == 1].head(60)
    csv_data = sample.to_csv(index=False).encode()

    client = TestClient(app)

    response = client.post(
        "/api/v1/upload/analyze",
        files={"file": ("test.csv", csv_data, "text/csv")}
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["total_engines"] == 1
    assert result["total_windows"] > 0
    assert len(result["results"]) == result["total_windows"]

    print("CUSTOM CSV UPLOAD PASSED")
    print("Engines:", result["total_engines"])
    print("Windows:", result["total_windows"])
    print("Anomalies:", result["anomaly_count"])

