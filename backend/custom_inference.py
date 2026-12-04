import numpy as np
import pandas as pd

from backend.inference import GhostSignalInference


class CustomCSVInference:

    def __init__(self, engine=None):
        # Allow Streamlit to inject its process-cached model instance.
        self.engine = engine or GhostSignalInference()
        self.config = self.engine.config
        self.sensors = self.config["active_sensors"]
        self.window_size = self.config["window_size"]

    def analyze(self, dataframe):

        df = dataframe.copy()
        required = ["engine_id", "cycle"] + self.sensors

        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                f"Missing required columns: {', '.join(missing)}"
            )

        df = df[required].copy()

        for column in required:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        if df[required].isnull().any().any():
            raise ValueError("CSV contains missing or non-numeric required values.")

        if not np.isfinite(df[required].to_numpy()).all():
            raise ValueError("CSV contains infinite values.")

        if (df["cycle"] <= 0).any():
            raise ValueError("Cycle values must be positive.")

        if (df["engine_id"] <= 0).any():
            raise ValueError("Engine IDs must be positive.")

        for column in ("engine_id", "cycle"):
            if not np.equal(df[column].to_numpy(), np.floor(df[column].to_numpy())).all():
                raise ValueError(f"{column} values must be whole numbers.")

        if df.duplicated(["engine_id", "cycle"]).any():
            raise ValueError("Duplicate engine_id and cycle combinations found.")

        # The model was trained on ordered, consecutive cycle windows. Do not
        # silently join observations across gaps and present them as contiguous.
        for engine_id, group in df.groupby("engine_id", sort=False):
            ordered_cycles = np.sort(group["cycle"].to_numpy(dtype=np.int64))
            if len(ordered_cycles) > 1 and not np.all(np.diff(ordered_cycles) == 1):
                raise ValueError(
                    f"Engine {int(engine_id)} has missing or non-consecutive cycle numbers. "
                    "Provide continuous cycle records for each engine."
                )

        scaler = self.engine.loader.scaler
        df[self.sensors] = scaler.transform(df[self.sensors])

        windows = []
        metadata = []

        for engine_id, group in df.groupby("engine_id", sort=True):

            group = group.sort_values("cycle")
            values = group[self.sensors].to_numpy(dtype=np.float32)
            cycles = group["cycle"].to_numpy()

            if len(group) < self.window_size:
                continue

            for start in range(0, len(group) - self.window_size + 1, 2):
                end = start + self.window_size

                windows.append(values[start:end])

                metadata.append({
                    "engine_id": int(engine_id),
                    "start_cycle": int(cycles[start]),
                    "end_cycle": int(cycles[end - 1])
                })

        if not windows:
            raise ValueError(
                f"No complete {self.window_size}-cycle windows found. "
                "Each engine needs at least 30 records."
            )

        scores, sensor_errors = self.engine.calculate_scores(windows)

        predictions = (scores > self.engine.threshold).astype(int)

        results = []

        for i, meta in enumerate(metadata):

            top = np.argsort(sensor_errors[i])[::-1][:5]

            health = 100 * np.exp(
                -scores[i] / max(self.engine.threshold, 1e-8)
            )

            results.append({
                **meta,
                "anomaly_score": float(scores[i]),
                "status": "ANOMALY" if predictions[i] else "NORMAL",
                "predicted_label": int(predictions[i]),
                "health_indicator": float(np.clip(health, 0, 100)),
                "top_sensors": [
                    {
                        "sensor": self.sensors[j],
                        "contribution": float(sensor_errors[i][j])
                    }
                    for j in top
                ]
            })

        return {
            "dataset": "User Uploaded CSV",
            "total_engines": int(df["engine_id"].nunique()),
            "total_windows": len(results),
            "anomaly_count": int(predictions.sum()),
            "normal_count": int((predictions == 0).sum()),
            "threshold": float(self.engine.threshold),
            "results": results
        }
