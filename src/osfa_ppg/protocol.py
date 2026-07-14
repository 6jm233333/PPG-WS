from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class ProtocolViolation(RuntimeError):
    pass


@dataclass(frozen=True)
class FrozenExternalProtocol:
    development_dataset: str = "MIMIC-III"
    external_dataset: str = "MC-MED"

    def assert_fit_dataset(self, dataset: str) -> None:
        if dataset != self.development_dataset:
            raise ProtocolViolation(
                f"Fitting is permitted only on {self.development_dataset}; got {dataset}"
            )

    def assert_external_dataset(self, dataset: str) -> None:
        if dataset != self.external_dataset:
            raise ProtocolViolation(
                f"External evaluation expects {self.external_dataset}; got {dataset}"
            )

    def validate_external_npz(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as payload:
            keys = set(payload.files)
        prohibited = {"x_train", "y_train", "x_val", "y_val"}
        leaked = sorted(keys & prohibited)
        if leaked:
            raise ProtocolViolation(
                f"External test archive contains development arrays: {leaked}"
            )
        required = {"x_test", "y_test"}
        if not required.issubset(keys):
            raise ProtocolViolation(f"External archive must contain {sorted(required)}")

    @staticmethod
    def assert_frozen_artifacts(artifact_dir: str | Path) -> None:
        root = Path(artifact_dir)
        required = {
            "model.pt",
            "preprocessor.json",
            "selection.json",
            "manifest.json",
        }
        missing = sorted(name for name in required if not (root / name).is_file())
        if missing:
            raise ProtocolViolation(f"Missing frozen MIMIC artifacts: {missing}")

