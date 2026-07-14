from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning

from .metrics import binary_metrics


PRIMARY_METRICS = ("F1", "AUPRC")
GROUP_COLUMNS = ["dataset", "regime", "family", "condition"]


def _primary_metrics(
    y: np.ndarray,
    ppg_probability: np.ndarray,
    ehr_probability: np.ndarray,
    ppg_threshold: float,
    ehr_threshold: float,
) -> dict[str, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UndefinedMetricWarning)
        warnings.filterwarnings("ignore", message="No positive class found", category=UserWarning)
        ppg = binary_metrics(y, ppg_probability, ppg_threshold)
        ehr = binary_metrics(y, ehr_probability, ehr_threshold)
    values: dict[str, float] = {}
    for metric in PRIMARY_METRICS:
        values[f"PPG_{metric}"] = ppg[metric]
        values[f"EHR_{metric}"] = ehr[metric]
        values[f"Delta_{metric}"] = ppg[metric] - ehr[metric]
    return values


def _percentile_interval(values: list[float], confidence: float) -> tuple[float, float, int]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return np.nan, np.nan, 0
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(finite, [alpha, 1.0 - alpha])
    return float(low), float(high), int(len(finite))


def _paired_permutation_pvalues(
    y: np.ndarray,
    ppg_probability: np.ndarray,
    ehr_probability: np.ndarray,
    ppg_threshold: float,
    ehr_threshold: float,
    replicates: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    if replicates <= 0:
        return {metric: np.nan for metric in PRIMARY_METRICS}

    observed = _primary_metrics(
        y, ppg_probability, ehr_probability, ppg_threshold, ehr_threshold
    )
    ppg_decision = (ppg_probability >= ppg_threshold).astype(int)
    ehr_decision = (ehr_probability >= ehr_threshold).astype(int)
    exceed = {metric: 0 for metric in PRIMARY_METRICS}

    for _ in range(replicates):
        swap = rng.random(len(y)) < 0.5
        ppg_prob = np.where(swap, ehr_probability, ppg_probability)
        ehr_prob = np.where(swap, ppg_probability, ehr_probability)
        ppg_pred = np.where(swap, ehr_decision, ppg_decision)
        ehr_pred = np.where(swap, ppg_decision, ehr_decision)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UndefinedMetricWarning)
            warnings.filterwarnings("ignore", message="No positive class found", category=UserWarning)
            permuted_auprc = (
                binary_metrics(y, ppg_prob, 0.5)["AUPRC"]
                - binary_metrics(y, ehr_prob, 0.5)["AUPRC"]
            )
        tp_ppg = int(((ppg_pred == 1) & (y == 1)).sum())
        fp_ppg = int(((ppg_pred == 1) & (y == 0)).sum())
        fn_ppg = int(((ppg_pred == 0) & (y == 1)).sum())
        tp_ehr = int(((ehr_pred == 1) & (y == 1)).sum())
        fp_ehr = int(((ehr_pred == 1) & (y == 0)).sum())
        fn_ehr = int(((ehr_pred == 0) & (y == 1)).sum())
        f1_ppg = 2 * tp_ppg / max(2 * tp_ppg + fp_ppg + fn_ppg, 1)
        f1_ehr = 2 * tp_ehr / max(2 * tp_ehr + fp_ehr + fn_ehr, 1)
        permuted = {"F1": f1_ppg - f1_ehr, "AUPRC": permuted_auprc}
        for metric in PRIMARY_METRICS:
            if abs(permuted[metric]) >= abs(observed[f"Delta_{metric}"]) - 1e-15:
                exceed[metric] += 1
    return {
        metric: float((exceed[metric] + 1) / (replicates + 1))
        for metric in PRIMARY_METRICS
    }


def per_label_uncertainty(
    data: pd.DataFrame,
    *,
    bootstrap_replicates: int = 2000,
    permutation_replicates: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    if bootstrap_replicates < 0 or permutation_replicates < 0:
        raise ValueError("Replicate counts must be non-negative")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    rows = []
    groups = list(data.groupby(GROUP_COLUMNS, sort=True))
    seeds = np.random.SeedSequence(seed).spawn(len(groups))
    for (keys, group), child_seed in zip(groups, seeds):
        rng = np.random.default_rng(child_seed)
        y = group["y_true"].to_numpy(int)
        ppg_probability = group["ppg_probability"].to_numpy(float)
        ehr_probability = group["ehr_probability"].to_numpy(float)
        ppg_threshold = float(group["ppg_threshold"].iloc[0])
        ehr_threshold = float(group["ehr_threshold"].iloc[0])
        draws = {
            f"{prefix}_{metric}": []
            for metric in PRIMARY_METRICS
            for prefix in ("PPG", "EHR", "Delta")
        }
        for _ in range(bootstrap_replicates):
            index = rng.integers(0, len(group), size=len(group))
            values = _primary_metrics(
                y[index],
                ppg_probability[index],
                ehr_probability[index],
                ppg_threshold,
                ehr_threshold,
            )
            for name, value in values.items():
                draws[name].append(value)

        row = dict(zip(GROUP_COLUMNS, keys))
        for name, values in draws.items():
            low, high, valid = _percentile_interval(values, confidence)
            row[f"{name}_CI_low"] = low
            row[f"{name}_CI_high"] = high
            row[f"{name}_bootstrap_valid"] = valid
        pvalues = _paired_permutation_pvalues(
            y,
            ppg_probability,
            ehr_probability,
            ppg_threshold,
            ehr_threshold,
            permutation_replicates,
            rng,
        )
        for metric, value in pvalues.items():
            row[f"Delta_{metric}_paired_permutation_p"] = value
        row["bootstrap_replicates"] = bootstrap_replicates
        row["permutation_replicates"] = permutation_replicates
        row["confidence_level"] = confidence
        rows.append(row)
    return pd.DataFrame(rows)


def positive_count_sensitivity(
    per_label: pd.DataFrame,
    thresholds: tuple[int, ...] = (1, 5, 10, 20),
) -> pd.DataFrame:
    rows = []
    for minimum in thresholds:
        if minimum < 1:
            raise ValueError("Positive-count thresholds must be positive")
        for (dataset, regime), group in per_label.groupby(["dataset", "regime"], sort=True):
            retained = group.loc[group["positive"].ge(minimum)]
            row = {
                "dataset": dataset,
                "regime": regime,
                "minimum_positive_count": minimum,
                "labels_total": int(len(group)),
                "labels_retained": int(len(retained)),
            }
            for metric in PRIMARY_METRICS:
                for prefix in ("PPG", "EHR", "Delta"):
                    values = retained[f"{prefix}_{metric}"].to_numpy(float)
                    row[f"{prefix}_{metric}_mean"] = (
                        float(np.nanmean(values)) if len(values) else np.nan
                    )
            rows.append(row)
    return pd.DataFrame(rows)
