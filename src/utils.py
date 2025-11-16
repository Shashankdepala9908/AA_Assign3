# utils.py
from pathlib import Path
import joblib
import numpy as np
import random
import pandas as pd


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


def save_model(obj, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_external_csv(path: str):
    return pd.read_csv(path)
