from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from osfa_ppg.features import BASE_COLUMNS, derive_full17, interpolate_full17


MANIFEST_COLUMNS = {
    "sample_id",
    "subject_id",
    "dataset",
    "regime",
    "condition",
    "family",
    "y",
    "split",
    "t0",
    "evidence_cutoff",
    "feature_window_end",
    "eligible",
    "exclusion_reason",
}


def validate_subject_split_registry(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"subject_id", "split"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Subject split registry is missing columns: {missing}")
    registry = frame.loc[:, ["subject_id", "split"]].copy()
    if registry["subject_id"].isna().any():
        raise ValueError("Subject split registry contains a missing subject_id")
    registry["subject_id"] = registry["subject_id"].astype(str).str.strip()
    if registry["subject_id"].eq("").any():
        raise ValueError("Subject split registry contains a blank subject_id")
    if registry["subject_id"].duplicated().any():
        raise ValueError("Subject split registry subject_id values must be unique")
    if registry["split"].isna().any():
        raise ValueError("Subject split registry contains a missing split")
    registry["split"] = registry["split"].astype(str).str.strip()
    invalid = sorted(set(registry["split"]) - {"train", "val", "test"})
    if invalid:
        raise ValueError(f"Subject split registry contains invalid split values: {invalid}")
    return registry


def validate_manifest(
    frame: pd.DataFrame,
    subject_split_registry: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if "condition" not in frame and "label" in frame:
        frame = frame.copy()
        frame["condition"] = frame["label"]
    missing = sorted(MANIFEST_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Task manifest is missing columns: {missing}")
    if frame["sample_id"].astype(str).duplicated().any():
        raise ValueError("sample_id must be unique within one task manifest")
    if not frame["y"].astype(int).isin([0, 1]).all():
        raise ValueError("y must be binary")
    eligible = frame["eligible"].astype(str).str.upper().isin(["Y", "TRUE", "1"])
    frame = frame.loc[eligible].copy()
    if frame.empty:
        raise ValueError("No eligible rows remain in the task manifest")
    if frame["exclusion_reason"].fillna("").astype(str).str.strip().ne("").any():
        raise ValueError("Eligible rows cannot carry an exclusion_reason")

    datasets = set(frame["dataset"].astype(str))
    regimes = set(frame["regime"].astype(str))
    conditions = set(frame["condition"].astype(str))
    families = set(frame["family"].astype(str))
    if len(datasets) != 1 or len(regimes) != 1 or len(conditions) != 1 or len(families) != 1:
        raise ValueError("Build one dataset, regime, condition, and family per invocation")
    dataset = next(iter(datasets))
    regime = next(iter(regimes))
    if dataset not in {"MIMIC-III", "MC-MED"}:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if regime not in {"warning", "prognosis", "chronic_status"}:
        raise ValueError(f"Unsupported regime: {regime}")

    t0 = pd.to_datetime(frame["t0"], errors="raise")
    cutoff = pd.to_datetime(frame["evidence_cutoff"], errors="raise")
    feature_end = pd.to_datetime(frame["feature_window_end"], errors="raise")
    if (cutoff <= t0).any() or (feature_end > cutoff).any():
        raise ValueError("Temporal leakage: invalid t0/cutoff or feature_window_end after cutoff")
    if regime in {"warning", "prognosis"}:
        duration_hours = (cutoff - t0).dt.total_seconds() / 3600.0
        if not np.allclose(duration_hours.to_numpy(float), 3.0, atol=1e-6):
            raise ValueError("Acute primary tasks require the frozen three-hour evidence window")

    if dataset == "MIMIC-III":
        if subject_split_registry is None:
            raise ValueError("MIMIC-III requires --subject-split-registry")
        if not set(frame["split"].astype(str)).issubset({"train", "val", "test"}):
            raise ValueError("MIMIC-III split values must be train, val, or test")
        if frame["subject_id"].isna().any():
            raise ValueError("Eligible MIMIC-III rows contain a missing subject_id")
        frame["subject_id"] = frame["subject_id"].astype(str).str.strip()
        if frame["subject_id"].eq("").any():
            raise ValueError("Eligible MIMIC-III rows contain a blank subject_id")
        registry = validate_subject_split_registry(subject_split_registry)
        assignments = registry.set_index("subject_id")["split"]
        expected_split = frame["subject_id"].map(assignments)
        missing_subjects = sorted(set(frame.loc[expected_split.isna(), "subject_id"]))
        if missing_subjects:
            raise ValueError(
                f"Eligible MIMIC-III subjects are missing from the split registry: {missing_subjects}"
            )
        mismatch = frame["split"].astype(str).ne(expected_split.astype(str))
        if mismatch.any():
            subject = str(frame.loc[mismatch, "subject_id"].iloc[0])
            raise ValueError(
                f"Manifest split does not match the global registry for subject_id={subject}"
            )
        subject_splits = frame.groupby("subject_id")["split"].nunique()
        if subject_splits.gt(1).any():
            raise ValueError("Subject leakage across MIMIC-III splits")
    elif set(frame["split"].astype(str)) != {"external_test"}:
        raise ValueError("MC-MED rows must be external_test")
    return frame.reset_index(drop=True)


def build_tensors(beats: pd.DataFrame, manifest: pd.DataFrame) -> dict[str, np.ndarray]:
    missing = sorted(({"sample_id", "beat_order"} | set(BASE_COLUMNS)) - set(beats.columns))
    if missing:
        raise ValueError(f"Beat table is missing columns: {missing}")
    unexpected = set(beats["sample_id"].astype(str)) - set(manifest["sample_id"].astype(str))
    if unexpected:
        raise ValueError(f"Beat table contains samples outside the eligible manifest: {len(unexpected)}")

    grouped = {str(key): group for key, group in beats.groupby("sample_id", sort=False)}
    tensors = []
    for sample_id in manifest["sample_id"].astype(str):
        if sample_id not in grouped:
            raise ValueError(f"No beat rows found for sample_id={sample_id}")
        sample_beats = grouped[sample_id].sort_values("beat_order", kind="stable")
        if len(sample_beats) < 2:
            raise ValueError(f"At least two valid beats are required for sample_id={sample_id}")
        tensors.append(interpolate_full17(derive_full17(sample_beats)))
    return {"x": np.stack(tensors).astype(np.float32), "y": manifest["y"].to_numpy(np.int64)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build one frozen Full17 task tensor from authorized beat-fiducial data"
    )
    parser.add_argument("--beats", required=True, help="Temporally ordered beat-level CSV")
    parser.add_argument("--manifest", required=True, help="Frozen task/cohort manifest CSV")
    parser.add_argument(
        "--subject-split-registry",
        help=(
            "Authorized local subject_id,split CSV; required for MIMIC-III and "
            "unused for MC-MED"
        ),
    )
    parser.add_argument("--output", required=True, help="Output directory")
    args = parser.parse_args()

    raw_manifest = pd.read_csv(
        args.manifest,
        low_memory=False,
        dtype={"subject_id": "string"},
    )
    registry = None
    if args.subject_split_registry:
        registry = pd.read_csv(
            args.subject_split_registry,
            low_memory=False,
            dtype={"subject_id": "string", "split": "string"},
        )
    manifest = validate_manifest(raw_manifest, registry)
    arrays = build_tensors(pd.read_csv(args.beats, low_memory=False), manifest)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    dataset = str(manifest["dataset"].iloc[0])
    payload: dict[str, np.ndarray] = {}
    ordered_rows = []
    if dataset == "MIMIC-III":
        for split in ("train", "val", "test"):
            mask = manifest["split"].eq(split).to_numpy()
            if not mask.any():
                raise ValueError(f"MIMIC-III manifest has no {split} rows")
            payload[f"x_{split}"] = arrays["x"][mask]
            payload[f"y_{split}"] = arrays["y"][mask]
            ordered_rows.append(manifest.loc[mask])
    else:
        payload["x_test"] = arrays["x"]
        payload["y_test"] = arrays["y"]
        ordered_rows.append(manifest)
    np.savez_compressed(output / "tensor.npz", **payload)
    pd.concat(ordered_rows, ignore_index=True).to_csv(output / "row_manifest.csv", index=False)
    print(f"Wrote {len(manifest)} tensors with shape 500x17 to {output}")


if __name__ == "__main__":
    main()
