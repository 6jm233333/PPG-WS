from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def expected_calibration_error(y: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y)
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (probability >= lower) & (
            probability <= upper if index == bins - 1 else probability < upper
        )
        if mask.any():
            ece += mask.mean() * abs(float(y[mask].mean()) - float(probability[mask].mean()))
    return float(ece) if total else float("nan")


def binary_metrics(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    probability = np.asarray(probability, dtype=float)
    prediction = (probability >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "F1": float(f1_score(y, prediction, zero_division=0)),
        "AUPRC": float(average_precision_score(y, probability)),
        "AUROC": float(roc_auc_score(y, probability)) if np.unique(y).size == 2 else float("nan"),
        "Brier": float(brier_score_loss(y, probability)),
        "ECE": expected_calibration_error(y, probability),
        "Sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "Specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "n": int(len(y)),
        "positive": int(y.sum()),
        "threshold": float(threshold),
    }


def select_f1_threshold(y: np.ndarray, probability: np.ndarray) -> tuple[float, dict[str, float]]:
    best_threshold = 0.5
    best_metrics = binary_metrics(y, probability, best_threshold)
    for threshold in np.round(np.linspace(0.05, 0.95, 91), 2):
        metrics = binary_metrics(y, probability, float(threshold))
        key = (metrics["F1"], metrics["Sensitivity"] + metrics["Specificity"], threshold)
        best_key = (
            best_metrics["F1"],
            best_metrics["Sensitivity"] + best_metrics["Specificity"],
            best_threshold,
        )
        if key > best_key:
            best_threshold, best_metrics = float(threshold), metrics
    return best_threshold, best_metrics


def select_chronic_threshold(
    y: np.ndarray,
    probability: np.ndarray,
    minimum_specificity: float,
) -> tuple[float, dict[str, float]]:
    """Select the chronic/status threshold used by the production experiment.

    Candidate thresholds combine a 0.01 grid, observed finite validation
    probabilities, and a value immediately above the observed maximum. Among
    candidates meeting the prespecified specificity floor, validation F1 is
    maximized with AUPRC and specificity as tie-breakers.
    """

    if not 0.0 <= minimum_specificity <= 1.0:
        raise ValueError("minimum_specificity must be between 0 and 1")
    probability = np.asarray(probability, dtype=float)
    finite = probability[np.isfinite(probability)]
    above_max = np.nextafter(float(finite.max()), np.inf) if finite.size else 1.0 + 1e-6
    candidates = np.unique(
        np.concatenate((np.linspace(0.0, 1.0, 101), finite, [above_max, 1.0 + 1e-6]))
    )
    best: tuple[tuple[float, float, float], float, dict[str, float]] | None = None
    for threshold in candidates:
        metrics = binary_metrics(y, probability, float(threshold))
        specificity = float(metrics["Specificity"])
        if not np.isfinite(specificity) or specificity < minimum_specificity:
            continue
        key = (float(metrics["F1"]), float(metrics["AUPRC"]), specificity)
        if best is None or key > best[0]:
            best = (key, float(threshold), metrics)
    if best is None:
        metrics = binary_metrics(y, probability, above_max)
        return above_max, metrics
    return best[1], best[2]
