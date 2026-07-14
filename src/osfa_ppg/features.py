from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd


FULL17_FEATURES = (
    "T_sp_Rel",
    "T_sp",
    "SI",
    "CV_T_pi",
    "A_off",
    "A_sp_Rel",
    "SI_Rel",
    "Tsys_Tdia",
    "Tu_Tpi",
    "Tb_Tpi",
    "CV_Pulse_Amplitude",
    "T_v",
    "Tu_Ta_Tpi",
    "DSI_Rel",
    "T_c_Rel",
    "A_off_Rel",
    "A_on_Rel",
)

BASE_COLUMNS = (
    "T_pi",
    "T_sp",
    "A_on",
    "A_sp",
    "A_off",
    "T_u",
    "T_v",
    "T_a",
    "T_b",
    "T_c",
)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.astype(float)
    result = numerator.astype(float) / denominator.where(denominator.abs() >= 1e-12)
    return result.replace([np.inf, -np.inf], np.nan)


def _relative(values: pd.Series, baseline_beats: int, epsilon: float) -> pd.Series:
    baseline = values.iloc[: max(1, min(baseline_beats, len(values)))].median(skipna=True)
    if not np.isfinite(baseline):
        return pd.Series(np.nan, index=values.index, dtype=float)
    return (values.astype(float) - float(baseline)) / (abs(float(baseline)) + epsilon)


def _rolling_cv(values: pd.Series, window: int) -> pd.Series:
    rolling = values.astype(float).rolling(window=window, min_periods=2)
    mean = rolling.mean()
    sd = rolling.std(ddof=1)
    return (sd / mean.where(mean.abs() >= 1e-12)).replace([np.inf, -np.inf], np.nan)


def derive_full17(
    beats: pd.DataFrame,
    *,
    baseline_beats: int = 10,
    variability_window: int = 10,
    relative_epsilon: float = 1e-12,
) -> pd.DataFrame:
    """Derive Full17 from temporally ordered beat fiducial measurements.

    Input timing values are seconds from pulse onset. Amplitudes are in the
    arbitrary units of the preprocessed PPG channel. The formulas implement the
    frozen Full17 feature dictionary distributed with this repository.
    """

    missing = [name for name in BASE_COLUMNS if name not in beats.columns]
    if missing:
        raise ValueError(f"Missing beat columns: {missing}")
    if len(beats) == 0:
        raise ValueError("At least one beat is required")

    frame = beats.loc[:, BASE_COLUMNS].astype(float).copy()
    t_dia = frame["T_pi"] - frame["T_sp"]
    pulse_amplitude = frame["A_sp"] - np.minimum(frame["A_on"], frame["A_off"])
    si = _safe_ratio(pulse_amplitude, frame["T_sp"])
    dsi = _safe_ratio(frame["A_sp"] - frame["A_off"], t_dia)

    out = pd.DataFrame(index=frame.index)
    if relative_epsilon <= 0:
        raise ValueError("relative_epsilon must be positive")
    out["T_sp_Rel"] = _relative(frame["T_sp"], baseline_beats, relative_epsilon)
    out["T_sp"] = frame["T_sp"]
    out["SI"] = si
    out["CV_T_pi"] = _rolling_cv(frame["T_pi"], variability_window)
    out["A_off"] = frame["A_off"]
    out["A_sp_Rel"] = _relative(frame["A_sp"], baseline_beats, relative_epsilon)
    out["SI_Rel"] = _relative(si, baseline_beats, relative_epsilon)
    out["Tsys_Tdia"] = _safe_ratio(frame["T_sp"], t_dia)
    out["Tu_Tpi"] = _safe_ratio(frame["T_u"], frame["T_pi"])
    out["Tb_Tpi"] = _safe_ratio(frame["T_b"], frame["T_pi"])
    out["CV_Pulse_Amplitude"] = _rolling_cv(pulse_amplitude, variability_window)
    out["T_v"] = frame["T_v"]
    out["Tu_Ta_Tpi"] = _safe_ratio(frame["T_u"] - frame["T_a"], frame["T_pi"])
    out["DSI_Rel"] = _relative(dsi, baseline_beats, relative_epsilon)
    out["T_c_Rel"] = _relative(frame["T_c"], baseline_beats, relative_epsilon)
    out["A_off_Rel"] = _relative(frame["A_off"], baseline_beats, relative_epsilon)
    out["A_on_Rel"] = _relative(frame["A_on"], baseline_beats, relative_epsilon)
    return out.loc[:, FULL17_FEATURES]


def interpolate_full17(features: pd.DataFrame, length: int = 500) -> np.ndarray:
    """Interpolate ordered beat rows to a fixed time-by-channel tensor."""

    if tuple(features.columns) != FULL17_FEATURES:
        raise ValueError("Full17 columns or channel order do not match the frozen schema")
    if len(features) < 2:
        raise ValueError("At least two beat rows are required for interpolation")

    old_axis = np.linspace(0.0, 1.0, len(features), dtype=np.float64)
    new_axis = np.linspace(0.0, 1.0, length, dtype=np.float64)
    output = np.empty((length, len(FULL17_FEATURES)), dtype=np.float32)
    for index, name in enumerate(FULL17_FEATURES):
        values = features[name].to_numpy(dtype=np.float64)
        finite = np.isfinite(values)
        if finite.sum() == 0:
            output[:, index] = np.nan
        elif finite.sum() == 1:
            output[:, index] = values[finite][0]
        else:
            output[:, index] = np.interp(new_axis, old_axis[finite], values[finite])
    return output


@dataclass(frozen=True)
class TensorPreprocessor:
    imputation: tuple[float, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    feature_names: tuple[str, ...] = FULL17_FEATURES

    @classmethod
    def fit(cls, x_train: np.ndarray) -> "TensorPreprocessor":
        validate_tensor(x_train)
        flat = x_train.reshape(-1, x_train.shape[-1]).astype(np.float64)
        imputation = np.nanmedian(flat, axis=0)
        imputation = np.where(np.isfinite(imputation), imputation, 0.0)
        filled = np.where(np.isfinite(flat), flat, imputation)
        mean = filled.mean(axis=0)
        scale = filled.std(axis=0, ddof=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        return cls(tuple(imputation), tuple(mean), tuple(scale))

    def transform(self, x: np.ndarray) -> np.ndarray:
        validate_tensor(x)
        imputation = np.asarray(self.imputation, dtype=np.float32)
        mean = np.asarray(self.mean, dtype=np.float32)
        scale = np.asarray(self.scale, dtype=np.float32)
        filled = np.where(np.isfinite(x), x, imputation)
        return ((filled - mean) / scale).astype(np.float32)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "TensorPreprocessor":
        return cls(
            tuple(payload["imputation"]),
            tuple(payload["mean"]),
            tuple(payload["scale"]),
            tuple(payload.get("feature_names", FULL17_FEATURES)),
        )


def validate_tensor(x: np.ndarray, *, allow_batch: bool = True) -> None:
    expected = (500, 17)
    if allow_batch and x.ndim == 3 and tuple(x.shape[1:]) == expected:
        return
    if x.ndim == 2 and tuple(x.shape) == expected:
        return
    raise ValueError(f"Expected [N, 500, 17] or [500, 17], got {tuple(x.shape)}")
