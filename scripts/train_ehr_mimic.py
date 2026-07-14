from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from osfa_ppg.ehr_baselines import (
    assert_same_rows,
    build_model_pipeline,
    canonicalize_columns,
    load_baseline_specs,
    predict_probability,
    resolve_family,
    select_available_features,
    validate_development_frame,
)
from osfa_ppg.io import save_json
from osfa_ppg.metrics import binary_metrics, select_f1_threshold
from osfa_ppg.protocol import FrozenExternalProtocol


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit one family-matched structured-EHR comparator on MIMIC-III")
    parser.add_argument("--data", required=True, help="De-identified EHR feature CSV")
    parser.add_argument(
        "--row-manifest",
        required=True,
        help=(
            "Matched PPG rows with sample_id, y, split, condition, regime, "
            "family, and evidence_cutoff"
        ),
    )
    parser.add_argument("--config", default="configs/ehr_baselines.yaml")
    parser.add_argument("--family", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--regime", required=True, choices=["warning", "prognosis", "chronic_status"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    FrozenExternalProtocol().assert_fit_dataset("MIMIC-III")
    config, specs = load_baseline_specs(args.config)
    spec = resolve_family(args.family, specs)
    frame = pd.read_csv(args.data, low_memory=False)
    frame = canonicalize_columns(frame, config["shared"]["column_aliases"])
    if "condition" not in frame and "label" in frame:
        frame["condition"] = frame["label"]
    validate_development_frame(frame, config["shared"]["required_columns"])
    matched_rows = pd.read_csv(args.row_manifest, low_memory=False)
    for candidate in (frame, matched_rows):
        if "condition" not in candidate and "label" in candidate:
            candidate["condition"] = candidate["label"]
    assert_same_rows(frame, matched_rows, split_required=True)

    frame_families = frame["family"].map(lambda value: resolve_family(str(value), specs).key)
    if set(frame_families) != {spec.key}:
        raise ValueError("Each run must contain the requested disease family only")
    if set(frame["condition"].astype(str)) != {args.label} or set(frame["regime"].astype(str)) != {args.regime}:
        raise ValueError("CLI label/regime do not match the feature ledger")

    train = frame.loc[frame["split"].eq("train")]
    val = frame.loc[frame["split"].eq("val")]
    test = frame.loc[frame["split"].eq("test")]
    numeric, categorical = select_available_features(
        train, spec, config["shared"]["forbidden_predictors"]
    )
    if train["y"].nunique() != 2 or val["y"].nunique() != 2:
        raise ValueError("Training and validation splits must each contain both classes")

    selected = None
    candidates = []
    for model_name in spec.candidate_models:
        try:
            model = build_model_pipeline(model_name, numeric, categorical, args.seed)
            model.fit(train[numeric + categorical], train["y"].astype(int))
            val_probability = predict_probability(model, val[numeric + categorical])
            threshold, val_metrics = select_f1_threshold(val["y"].to_numpy(int), val_probability)
            row = {"model": model_name, "fit_status": "complete", "operating_threshold": threshold, **val_metrics}
            candidates.append(row)
            key = (row["AUPRC"], row["F1"], row["Sensitivity"] + row["Specificity"])
            if selected is None or key > selected[0]:
                selected = (key, model, row)
        except Exception as error:
            candidates.append(
                {"model": model_name, "fit_status": "failed", "error_type": type(error).__name__}
            )

    if selected is None:
        raise RuntimeError("No EHR candidate model completed")
    _, model, selection = selected
    threshold = float(selection["operating_threshold"])
    test_probability = predict_probability(model, test[numeric + categorical])
    test_metrics = binary_metrics(test["y"].to_numpy(int), test_probability, threshold)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "model.joblib")
    save_json(output / "selection.json", {"selected": selection, "candidates": candidates})
    save_json(
        output / "feature_manifest.json",
        {
            "numeric": numeric,
            "categorical": categorical,
            "missingness": config["missingness"],
            "column_aliases": config["shared"]["column_aliases"],
            "family_aliases": [spec.key, spec.display_name, *spec.aliases],
        },
    )
    save_json(
        output / "manifest.json",
        {
            "protocol": config["protocol"],
            "development_dataset": config["development_dataset"],
            "evaluation_scope": config["evaluation_scope"],
            "fit_dataset": "MIMIC-III",
            "selection_dataset": "MIMIC-III",
            "evaluation_dataset": "MIMIC-III",
            "reference_type": "dataset_specific",
            "family": spec.display_name,
            "family_key": spec.key,
            "label": args.label,
            "regime": args.regime,
            "reference_name": spec.reference_name,
            "citation_keys": list(spec.citation_keys),
            "dois": list(spec.dois),
            "source_model_families": list(spec.source_model_families),
            "reference_endpoint": spec.reference_endpoint,
            "implementation_scope": spec.implementation_scope,
            "matched_rows_verified": True,
            "subject_disjoint_splits": True,
            "test_used_for_selection": False,
            "seed": args.seed,
        },
    )
    save_json(output / "mimic_test_metrics.json", test_metrics)
    pd.DataFrame(
        {
            "sample_id": test["sample_id"].astype(str),
            "dataset": "MIMIC-III",
            "split": "test",
            "family": spec.display_name,
            "condition": args.label,
            "regime": args.regime,
            "evidence_cutoff": test["evidence_cutoff"].astype(str),
            "y_true": test["y"].astype(int),
            "ehr_probability": test_probability,
            "ehr_threshold": threshold,
        }
    ).to_csv(output / "mimic_test_predictions.csv", index=False)
    save_json(
        output / "mimic_test_predictions.provenance.json",
        {
            "method": "PPG-WS",
            "modality": "EHR",
            "fit_dataset": "MIMIC-III",
            "selection_dataset": "MIMIC-III",
            "evaluation_dataset": "MIMIC-III",
            "reference_type": "dataset_specific",
        },
    )


if __name__ == "__main__":
    main()
