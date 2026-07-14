from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from .features import TensorPreprocessor, validate_tensor


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_training_npz(path: str | Path) -> dict[str, np.ndarray]:
    required = {"x_train", "y_train", "x_val", "y_val", "x_test", "y_test"}
    with np.load(path, allow_pickle=False) as payload:
        missing = sorted(required - set(payload.files))
        if missing:
            raise ValueError(f"Training archive is missing {missing}")
        arrays = {name: payload[name] for name in required}
    for split in ("train", "val", "test"):
        validate_tensor(arrays[f"x_{split}"])
        if len(arrays[f"x_{split}"]) != len(arrays[f"y_{split}"]):
            raise ValueError(f"Length mismatch in {split}")
    return arrays


def load_external_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        x, y = payload["x_test"], payload["y_test"]
    validate_tensor(x)
    if len(x) != len(y):
        raise ValueError("External x_test/y_test length mismatch")
    return x.astype(np.float32), y.astype(np.int64)


def save_json(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_preprocessor(path: str | Path, preprocessor: TensorPreprocessor) -> None:
    save_json(path, preprocessor.to_dict())


def load_preprocessor(path: str | Path) -> TensorPreprocessor:
    return TensorPreprocessor.from_dict(load_json(path))
