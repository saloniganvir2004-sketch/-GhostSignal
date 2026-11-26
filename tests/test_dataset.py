import json
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "CMAPSSData"
MODEL = BASE / "models"

def test_dataset_files_exist():
    assert (DATA / "train_FD001.txt").exists()
    assert (DATA / "test_FD001.txt").exists()
    assert (DATA / "RUL_FD001.txt").exists()

def test_dataset_shapes_and_sensors():
    with open(MODEL / "config.json") as f:
        config = json.load(f)

    columns = (
        ["engine_id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    train = pd.read_csv(
        DATA / "train_FD001.txt",
        sep=r"\s+", header=None, names=columns
    )

    test = pd.read_csv(
        DATA / "test_FD001.txt",
        sep=r"\s+", header=None, names=columns
    )

    rul = pd.read_csv(DATA / "RUL_FD001.txt", header=None)

    assert train.shape == (20631, 26)
    assert test.shape == (13096, 26)
    assert rul.shape == (100, 1)
    assert all(s in columns for s in config["active_sensors"])
