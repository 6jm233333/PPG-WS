from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import binary_metrics


PREDICTION_COLUMNS = {
    "dataset",
    "regime",
    "family",
    "condition",
    "evidence_cutoff",
    "y_true",
    "ppg_probability",
    "ehr_probability",
    "ppg_threshold",
    "ehr_threshold",
    "ppg_fit_dataset",
    "ppg_selection_dataset",
    "ppg_evaluation_dataset",
    "ppg_test_refit",
    "ehr_fit_dataset",
    "ehr_selection_dataset",
    "ehr_evaluation_dataset",
    "ehr_reference_type",
}


def read_prediction_ledgers(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    files = [root] if root.is_file() else sorted(root.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV prediction ledgers under {root}")
    frames = [pd.read_csv(path) for path in files]
    data = pd.concat(frames, ignore_index=True)
    if "condition" not in data and "label" in data:
        data["condition"] = data["label"]
    missing = sorted(PREDICTION_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(f"Prediction ledgers are missing columns: {missing}")
    mcmed = data.dataset.eq("MC-MED")
    if "split" in data and not data.loc[mcmed, "split"].eq("external_test").all():
        raise ValueError("Every MC-MED prediction row must be external_test")
    if data[list(PREDICTION_COLUMNS)].isna().any().any():
        raise ValueError("Paired prediction ledgers contain missing required values")
    if not data["ppg_fit_dataset"].eq("MIMIC-III").all() or not data[
        "ppg_selection_dataset"
    ].eq("MIMIC-III").all():
        raise ValueError("All PPG artifacts must originate from MIMIC-III fitting and selection")
    if not data["ppg_evaluation_dataset"].eq(data["dataset"]).all():
        raise ValueError("PPG evaluation provenance does not match the row dataset")
    refit = data.loc[mcmed, "ppg_test_refit"].map(
        lambda value: str(value).strip().casefold() in {"true", "1", "yes"}
    )
    if refit.any():
        raise ValueError("MC-MED cannot be used to refit PPG")
    for column in ("ehr_fit_dataset", "ehr_selection_dataset", "ehr_evaluation_dataset"):
        if not data[column].eq(data["dataset"]).all():
            raise ValueError(f"Dataset-specific EHR provenance mismatch in {column}")
    if not data["ehr_reference_type"].eq("dataset_specific").all():
        raise ValueError("EHR predictions must be marked as dataset-specific references")
    return data


def per_label_metrics(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = ["dataset", "regime", "family", "condition"]
    for keys, group in data.groupby(group_columns, sort=True):
        ppg_threshold = float(group["ppg_threshold"].iloc[0])
        ehr_threshold = float(group["ehr_threshold"].iloc[0])
        if group["ppg_threshold"].nunique() != 1 or group["ehr_threshold"].nunique() != 1:
            raise ValueError(f"Threshold changed inside label group {keys}")
        y = group["y_true"].to_numpy(dtype=int)
        ppg = binary_metrics(y, group["ppg_probability"].to_numpy(float), ppg_threshold)
        row = dict(zip(group_columns, keys))
        row.update({"n": len(group), "positive": int(y.sum()), "negative": int(len(y) - y.sum())})
        ehr = binary_metrics(
            y,
            group["ehr_probability"].to_numpy(float),
            ehr_threshold,
        )
        for metric in ("F1", "AUPRC", "AUROC", "Brier", "ECE", "Sensitivity", "Specificity"):
            row[f"PPG_{metric}"] = ppg[metric]
            row[f"EHR_{metric}"] = ehr[metric]
            row[f"Delta_{metric}"] = ppg[metric] - ehr[metric]
        rows.append(row)
    return pd.DataFrame(rows)


def macro_summary(per_label: pd.DataFrame) -> pd.DataFrame:
    metrics = ["F1", "AUPRC", "AUROC", "Brier", "ECE", "Sensitivity", "Specificity"]
    rows = []
    for (dataset, regime), group in per_label.groupby(["dataset", "regime"], sort=True):
        row = {
            "dataset": dataset,
            "regime": regime,
            "labels": len(group),
            "N": int(group["n"].sum()),
            "Pos": int(group["positive"].sum()),
        }
        for metric in metrics:
            for prefix in ("PPG", "EHR", "Delta"):
                values = group[f"{prefix}_{metric}"].to_numpy(float)
                row[f"{prefix}_{metric}_mean"] = float(np.nanmean(values))
                row[f"{prefix}_{metric}_sd"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def compare_reference(actual: pd.DataFrame, reference: pd.DataFrame, tolerance: float = 5e-4) -> list[str]:
    key = ["dataset", "regime"]
    failures = []
    if reference.duplicated(key).any() or actual.duplicated(key).any():
        return ["Reference or reconstructed summary contains duplicate dataset/regime blocks"]
    reference_rows = reference.set_index(key, drop=False)
    actual_rows = actual.set_index(key, drop=False)
    blocks = sorted(set(reference_rows.index) | set(actual_rows.index))
    for block in blocks:
        if block not in reference_rows.index or block not in actual_rows.index:
            failures.append(f"Missing table block: dataset={block[0]}, regime={block[1]}")
            continue
        expected_row = reference_rows.loc[block]
        observed_row = actual_rows.loc[block]
        for reference_column, actual_column in (
            ("labels", "labels"),
            ("N", "N"),
            ("positive", "Pos"),
        ):
            expected_count = int(expected_row[reference_column])
            observed_count = int(observed_row[actual_column])
            if expected_count != observed_count:
                failures.append(
                    f"{block[0]}/{block[1]} {reference_column}: "
                    f"expected {expected_count}, got {observed_count}"
                )
        for column in ("PPG_F1", "EHR_F1", "PPG_AUPRC", "EHR_AUPRC"):
            expected = float(expected_row[column])
            observed = float(observed_row[f"{column}_mean"])
            if abs(expected - observed) > tolerance:
                failures.append(
                    f"{block[0]}/{block[1]} {column}: expected {expected}, got {observed}"
                )
    return failures
