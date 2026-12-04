from functools import lru_cache
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.inference import GhostSignalInference
from backend.intelligence import (
    profile_from_training_data,
    analyze_sensor_behavior
)
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="GhostSignal API",
    description="Predictive Maintenance and Anomaly Detection",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

@lru_cache(maxsize=1)
def get_data():
    engine = GhostSignalInference()
    return engine.evaluate_fd001()

def normalize(item):
    score = item.get("anomaly_score", item.get("score", 0))
    status = item.get("status")

    predicted = item.get("predicted_label")
    if predicted is None:
        predicted = int(str(status).upper() in ("ANOMALY", "ANOMALOUS"))

    cycles = item.get("cycles", (None, None))

    return {
        "engine_id": item.get("engine_id", item.get("engine")),
        "start_cycle": item.get("start_cycle", cycles[0]),
        "end_cycle": item.get("end_cycle", cycles[1]),
        "anomaly_score": float(score),
        "status": "ANOMALY" if predicted else "NORMAL",
        "predicted_label": int(predicted),
        "actual_label": item.get("actual_label"),
        "remaining_useful_life": item.get("remaining_useful_life"),
        "health_indicator": item.get("health_indicator", item.get("health"))
    }

@app.get("/")
def root():
    return {
        "application": "GhostSignal",
        "version": "1.0.0",
        "status": "online"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/api/v1/dashboard")
def dashboard():
    try:
        data = get_data()
        results = [normalize(x) for x in data["results"]]

        return {
            "dataset": data["dataset"],
            "total_engines": data["total_engines"],
            "total_windows": data["total_windows"],
            "anomaly_count": data["anomaly_count"],
            "normal_count": data["normal_count"],
            "threshold": data["threshold"],
            "results": results
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.get("/api/v1/engines")
def engines():
    data = dashboard()
    grouped = {}

    for row in data["results"]:
        engine_id = row["engine_id"]
        grouped.setdefault(engine_id, []).append(row)

    return [
        {
            "engine_id": engine_id,
            "total_windows": len(rows),
            "anomalies": sum(x["predicted_label"] for x in rows),
            "latest_score": rows[-1]["anomaly_score"],
            "latest_status": rows[-1]["status"],
            "latest_health": rows[-1]["health_indicator"]
        }
        for engine_id, rows in sorted(grouped.items())
    ]

@app.get("/api/v1/engines/{engine_id}")
def engine_detail(engine_id: int):
    data = dashboard()
    rows = [
        x for x in data["results"]
        if x["engine_id"] == engine_id
    ]

    if not rows:
        raise HTTPException(status_code=404, detail="Engine not found")

    return {"engine_id": engine_id, "windows": rows}

# Custom CSV analysis endpoint
import io
import pandas as pd
from fastapi import UploadFile, File
from backend.custom_inference import CustomCSVInference

@app.post("/api/v1/upload/analyze")
async def analyze_uploaded_csv(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file.")

    try:
        content = await file.read()

        if len(content) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Maximum upload size is 25 MB.")

        dataframe = pd.read_csv(io.BytesIO(content))

        analyzer = CustomCSVInference()
        return analyzer.analyze(dataframe)

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --------------------------------------------------
# GHOSTSIGNAL MACHINE INTELLIGENCE API
# --------------------------------------------------

BASELINE_PATH = BASE_DIR / "models" / "healthy_baseline.json"
DATA_PATH = BASE_DIR / "data" / "CMAPSSData" / "train_FD001.txt"


@lru_cache(maxsize=1)
def load_healthy_baseline():
    if BASELINE_PATH.exists():
        with open(BASELINE_PATH) as f:
            return json.load(f)

    baseline = profile_from_training_data(DATA_PATH)
    BASELINE_PATH.parent.mkdir(exist_ok=True)
    with open(BASELINE_PATH, "w") as f:
        json.dump(baseline, f, indent=2)
    return baseline


@app.get("/api/v1/intelligence/baseline")
def intelligence_baseline():
    baseline = load_healthy_baseline()
    return {
        "observations": baseline["observations"],
        "sensor_count": len(baseline["sensors"]),
        "sensors": baseline["sensors"],
        "status": "ready"
    }


@app.post("/api/v1/intelligence/analyze")
async def intelligence_analyze(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file.")

    try:
        content = await file.read()

        if len(content) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Maximum upload size is 25 MB.")

        dataframe = pd.read_csv(io.BytesIO(content))
        baseline = load_healthy_baseline()

        result = analyze_sensor_behavior(dataframe, baseline)

        return {
            "analysis_type": "sensor_forensics",
            "baseline_observations": baseline["observations"],
            "engine_ids": (
                dataframe["engine_id"].unique().tolist()
                if "engine_id" in dataframe.columns else []
            ),
            **result
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
