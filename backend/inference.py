import json
import numpy as np
import torch

from pathlib import Path
from backend.model import Generator
from backend.data_loader import CMapssDataLoader


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


class GhostSignalInference:

    def __init__(self):

        with open(MODEL_DIR / "config.json") as f:
            self.config = json.load(f)

        self.device = torch.device("cpu")

        self.loader = CMapssDataLoader()

        self.threshold = float(
            np.load(MODEL_DIR / "anomaly_threshold.npy")
        )

        self.generator = Generator(
            input_dim=self.config["input_dim"],
            hidden_dim=self.config["hidden_dim"],
            latent_dim=self.config["latent_dim"]
        )

        state = torch.load(
            MODEL_DIR / "generator.pth",
            map_location=self.device,
            weights_only=True
        )

        self.generator.load_state_dict(state)
        self.generator.to(self.device)
        self.generator.eval()

    def calculate_scores(self, windows, batch_size=256):

        tensor = torch.tensor(
            np.asarray(windows, dtype=np.float32),
            dtype=torch.float32
        )

        scores = []
        sensor_errors = []

        with torch.no_grad():

            for start in range(0, len(tensor), batch_size):

                batch = tensor[start:start + batch_size]
                batch = batch.to(self.device)

                reconstructed, _ = self.generator(batch)

                absolute_error = torch.abs(
                    batch - reconstructed
                )

                # Same calculation as original Colab.
                error = absolute_error.mean(dim=(1, 2))

                # Same sensor explanation calculation.
                sensor_error = absolute_error.mean(dim=1)

                scores.extend(error.cpu().numpy())
                sensor_errors.extend(sensor_error.cpu().numpy())

        return (
            np.asarray(scores),
            np.asarray(sensor_errors)
        )

    def evaluate_fd001(self):

        train, test, rul = self.loader.load_fd001()

        scaled_test = self.loader.scale_test_data(test)

        windows, labels, metadata = (
            self.loader.create_test_windows(
                scaled_test,
                rul,
                stride=2
            )
        )

        scores, sensor_errors = self.calculate_scores(windows)

        predictions = (
            scores > self.threshold
        ).astype(int)

        results = []

        for i in range(len(scores)):

            top_indices = np.argsort(
                sensor_errors[i]
            )[::-1][:5]

            health_score = 100 * np.exp(
                -scores[i] / max(self.threshold, 1e-8)
            )

            results.append({
                **metadata[i],
                "anomaly_score": float(scores[i]),
                "threshold": self.threshold,
                "status": (
                    "ANOMALY"
                    if predictions[i] == 1
                    else "NORMAL"
                ),
                "actual_label": int(labels[i]),
                "predicted_label": int(predictions[i]),
                "health_indicator": float(
                    np.clip(health_score, 0, 100)
                ),
                "top_sensors": [
                    {
                        "sensor": self.config["active_sensors"][j],
                        "contribution": float(
                            sensor_errors[i][j]
                        )
                    }
                    for j in top_indices
                ]
            })

        return {
            "dataset": "NASA C-MAPSS FD001",
            "total_engines": int(test["engine_id"].nunique()),
            "total_windows": len(results),
            "anomaly_count": int(predictions.sum()),
            "normal_count": int((predictions == 0).sum()),
            "threshold": self.threshold,
            "results": results
        }
