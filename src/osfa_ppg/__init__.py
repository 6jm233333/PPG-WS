"""PPG-WS reproducibility utilities (historical import path: osfa_ppg)."""

from .features import FULL17_FEATURES
from .protocol import FrozenExternalProtocol, ProtocolViolation

__all__ = [
    "FULL17_FEATURES",
    "FrozenExternalProtocol",
    "ProtocolViolation",
    "ResNet1D",
    "resnet1d18",
]


def __getattr__(name: str):
    if name in {"ResNet1D", "resnet1d18"}:
        from .models import ResNet1D, resnet1d18

        return {"ResNet1D": ResNet1D, "resnet1d18": resnet1d18}[name]
    raise AttributeError(name)
