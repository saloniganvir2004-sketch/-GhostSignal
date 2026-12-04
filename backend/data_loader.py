import json
import pandas as pd
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "CMAPSSData"
MODEL_DIR = BASE_DIR / "models"

COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


class CMapssDataLoader:

    def __init__(self):
        with open(MODEL_DIR / "config.json") as f:
            self.config = json.load(f)

        self.sensors = self.config["active_sensors"]
        self.scaler = joblib.load(MODEL_DIR / "scaler.pkl")

    def load_fd001(self):

        train = pd.read_csv(
            DATA_DIR / "train_FD001.txt",
            sep=r"\s+",
            header=None,
            names=COLUMNS
        )

        test = pd.read_csv(
            DATA_DIR / "test_FD001.txt",
            sep=r"\s+",
            header=None,
            names=COLUMNS
        )

        rul = pd.read_csv(
            DATA_DIR / "RUL_FD001.txt",
            sep=r"\s+",
            header=None,
            names=["final_RUL"]
        )

        return train, test, rul

    def scale_test_data(self, test):

        test = test.copy()

        test[self.sensors] = self.scaler.transform(
            test[self.sensors]
        )

        return test

    def create_test_windows(
        self,
        test,
        rul,
        stride=2
    ):

        sequences = []
        labels = []
        metadata = []

        engine_ids = sorted(test["engine_id"].unique())

        if len(engine_ids) != len(rul):
            raise ValueError("Engine count and RUL count differ.")

        window_size = self.config["window_size"]

        for index, engine_id in enumerate(engine_ids):

            engine = test[
                test["engine_id"] == engine_id
            ].sort_values("cycle")

            values = engine[self.sensors].to_numpy()
            cycles = engine["cycle"].to_numpy()

            final_cycle = cycles[-1]

            for start in range(
                0,
                len(values) - window_size + 1,
                stride
            ):

                end = start + window_size

                window = values[start:end]

                last_cycle = cycles[end - 1]

                remaining_life = (
                    final_cycle
                    - last_cycle
                    + rul.iloc[index]["final_RUL"]
                )

                label = int(
                    remaining_life
                    <= self.config["anomaly_rul_threshold"]
                )

                sequences.append(window)
                labels.append(label)

                metadata.append({
                    "engine_id": int(engine_id),
                    "start_cycle": int(cycles[start]),
                    "end_cycle": int(last_cycle),
                    "remaining_useful_life": float(remaining_life)
                })

        return sequences, labels, metadata
