from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROW_KEYS = [
    "sample_id",
    "dataset",
    "split",
    "condition",
    "regime",
    "family",
    "evidence_cutoff",
]
RELEASE_COLUMNS = [
    "dataset",
    "split",
    "condition",
    "regime",
    "family",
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
]


def read_prediction_outputs(path: str | Path) -> pd.DataFrame:
    root = Path(path)
    files = [root] if root.is_file() else sorted(root.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No prediction CSV files found at {root}")
    return pd.concat([pd.read_csv(file, low_memory=False) for file in files], ignore_index=True)


def read_provenance(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Prediction provenance must be a JSON object")
    return payload


def _normalize_common(frame: pd.DataFrame) -> pd.DataFrame:
    aliases = {"y": "y_true", "label": "condition"}
    for source, target in aliases.items():
        if target not in frame and source in frame:
            frame[target] = frame[source]
    required = set(ROW_KEYS) | {"y_true"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Predictions are missing exact-match columns: {missing}")
    for column in ("sample_id", "dataset", "split", "condition", "regime", "family", "evidence_cutoff"):
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Prediction column {column} contains missing or blank values")
        frame[column] = frame[column].astype(str)
    frame["y_true"] = frame["y_true"].astype(int)
    if not frame["y_true"].isin([0, 1]).all():
        raise ValueError("y_true must be binary")
    return frame


def _normalize_ppg(frame: pd.DataFrame) -> pd.DataFrame:
    aliases = {"probability": "ppg_probability", "threshold": "ppg_threshold"}
    frame = frame.rename(columns={key: value for key, value in aliases.items() if key in frame})
    frame = _normalize_common(frame)
    missing = sorted({"ppg_probability", "ppg_threshold"} - set(frame.columns))
    if missing:
        raise ValueError(f"PPG predictions are missing columns: {missing}")
    return frame


def _normalize_ehr(frame: pd.DataFrame) -> pd.DataFrame:
    frame = _normalize_common(frame)
    missing = sorted({"ehr_probability", "ehr_threshold"} - set(frame.columns))
    if missing:
        raise ValueError(f"EHR predictions are missing columns: {missing}")
    return frame


def _validate_provenance(
    dataset: str,
    ppg_provenance: dict,
    ehr_provenance: dict,
) -> None:
    required = {"modality", "fit_dataset", "selection_dataset", "evaluation_dataset"}
    for name, payload in (("PPG", ppg_provenance), ("EHR", ehr_provenance)):
        missing = sorted(required - set(payload))
        if missing:
            raise ValueError(f"{name} provenance is missing fields: {missing}")
        if payload["modality"] != name:
            raise ValueError(f"{name} provenance has the wrong modality")

    if (
        ppg_provenance["fit_dataset"] != "MIMIC-III"
        or ppg_provenance["selection_dataset"] != "MIMIC-III"
        or ppg_provenance["evaluation_dataset"] != dataset
    ):
        raise ValueError("PPG provenance must show MIMIC-III fitting/selection and row-dataset evaluation")
    if dataset == "MC-MED" and (
        ppg_provenance.get("frozen_for_external") is not True
        or ppg_provenance.get("test_refit") is not False
    ):
        raise ValueError("MC-MED PPG provenance must be frozen and must prohibit test refitting")

    if (
        ehr_provenance["fit_dataset"] != dataset
        or ehr_provenance["selection_dataset"] != dataset
        or ehr_provenance["evaluation_dataset"] != dataset
        or ehr_provenance.get("reference_type") != "dataset_specific"
    ):
        raise ValueError("EHR provenance must be dataset-specific with no cross-system transfer")


def merge_prediction_frames(
    ppg: pd.DataFrame,
    ehr: pd.DataFrame,
    *,
    ppg_provenance: dict,
    ehr_provenance: dict,
    keep_sample_id: bool = False,
) -> pd.DataFrame:
    ppg = _normalize_ppg(ppg.copy())
    ehr = _normalize_ehr(ehr.copy())

    datasets = set(ppg["dataset"]) | set(ehr["dataset"])
    if len(datasets) != 1 or not datasets.issubset({"MIMIC-III", "MC-MED"}):
        raise ValueError(f"A merge must contain exactly one supported dataset; got {sorted(datasets)}")
    dataset = next(iter(datasets))
    if dataset == "MC-MED":
        for name, frame in (("PPG", ppg), ("EHR", ehr)):
            if set(frame["split"]) != {"external_test"}:
                raise ValueError(f"Every MC-MED {name} evaluation row must be external_test")
    _validate_provenance(dataset, ppg_provenance, ehr_provenance)

    for name, frame in (("PPG", ppg), ("EHR", ehr)):
        if frame.duplicated(ROW_KEYS).any():
            duplicate = frame.loc[frame.duplicated(ROW_KEYS, keep=False), ROW_KEYS].iloc[0]
            raise ValueError(f"{name} predictions contain a duplicate row: {duplicate.to_dict()}")

    ppg_columns = ROW_KEYS + ["y_true", "ppg_probability", "ppg_threshold"]
    ehr_columns = ROW_KEYS + ["y_true", "ehr_probability", "ehr_threshold"]
    merged = ppg[ppg_columns].merge(
        ehr[ehr_columns],
        on=ROW_KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_ppg", "_ehr"),
    )
    unmatched = merged.loc[merged["_merge"].ne("both")]
    if not unmatched.empty:
        counts = unmatched["_merge"].value_counts().to_dict()
        raise ValueError(f"PPG and EHR evaluation rows are not identical: {counts}")
    if not merged["y_true_ppg"].equals(merged["y_true_ehr"]):
        raise ValueError("PPG and EHR targets differ on matched rows")
    merged["y_true"] = merged["y_true_ppg"].astype(int)

    for column in ("ppg_probability", "ehr_probability", "ppg_threshold", "ehr_threshold"):
        if merged[column].isna().any():
            raise ValueError(f"Merged ledger contains missing {column} values")

    merged["ppg_fit_dataset"] = ppg_provenance["fit_dataset"]
    merged["ppg_selection_dataset"] = ppg_provenance["selection_dataset"]
    merged["ppg_evaluation_dataset"] = ppg_provenance["evaluation_dataset"]
    merged["ppg_test_refit"] = bool(ppg_provenance.get("test_refit", False))
    merged["ehr_fit_dataset"] = ehr_provenance["fit_dataset"]
    merged["ehr_selection_dataset"] = ehr_provenance["selection_dataset"]
    merged["ehr_evaluation_dataset"] = ehr_provenance["evaluation_dataset"]
    merged["ehr_reference_type"] = ehr_provenance["reference_type"]

    columns = (["sample_id"] if keep_sample_id else []) + RELEASE_COLUMNS
    output = merged.loc[:, columns].copy()
    return output.sort_values(
        ["dataset", "regime", "family", "condition"]
        + (["sample_id"] if keep_sample_id else []),
        kind="stable",
    ).reset_index(drop=True)


def merge_prediction_outputs(
    ppg_path: str | Path,
    ehr_path: str | Path,
    *,
    ppg_provenance_path: str | Path,
    ehr_provenance_path: str | Path,
    keep_sample_id: bool = False,
) -> pd.DataFrame:
    return merge_prediction_frames(
        read_prediction_outputs(ppg_path),
        read_prediction_outputs(ehr_path),
        ppg_provenance=read_provenance(ppg_provenance_path),
        ehr_provenance=read_provenance(ehr_provenance_path),
        keep_sample_id=keep_sample_id,
    )
