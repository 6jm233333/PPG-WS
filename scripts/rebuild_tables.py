from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from osfa_ppg.statistics import per_label_uncertainty, positive_count_sensitivity
from osfa_ppg.tables import (
    compare_reference,
    macro_summary,
    per_label_metrics,
    read_prediction_ledgers,
)


def validate_reference(root: Path) -> None:
    core = pd.read_csv(root / "tables" / "core_task_summary.csv")
    if len(core) != 6:
        raise RuntimeError("Core summary must contain six dataset-regime rows")
    if set(core.loc[core.dataset.eq("MC-MED"), "evaluation_role"]) != {"frozen_external_test"}:
        raise RuntimeError("MC-MED core rows are not marked frozen external")
    paired_columns = ["EHR_F1", "Delta_F1", "EHR_AUPRC", "Delta_AUPRC"]
    if core[paired_columns].isna().any().any():
        raise RuntimeError("Both datasets must contain complete paired PPG--EHR summaries")
    taxonomy = pd.read_csv(root / "tables" / "disease_taxonomy.csv")
    acute = set(taxonomy.loc[taxonomy.label_space.eq("acute"), "disease_id"])
    chronic = set(taxonomy.loc[taxonomy.label_space.eq("chronic_status"), "disease_id"])
    if len(acute) != 24 or len(chronic) != 39 or acute & chronic:
        raise RuntimeError("Frozen label spaces must be 24 acute, 39 chronic/status, and disjoint")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild metrics from de-identified ledgers")
    parser.add_argument("--predictions")
    parser.add_argument("--output", default="reproduced_tables")
    parser.add_argument(
        "--reference",
        help="Reference core-task CSV; defaults to tables/core_task_summary.csv",
    )
    parser.add_argument("--tolerance", type=float, default=5e-4)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--permutation-replicates", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--small-sample-n", type=int, default=20)
    parser.add_argument("--small-sample-positive", type=int, default=5)
    parser.add_argument("--small-sample-negative", type=int, default=5)
    parser.add_argument(
        "--positive-count-thresholds",
        default="1,5,10,20",
        help="Comma-separated positive counts for macro sensitivity analysis",
    )
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    validate_reference(root)
    if args.reference_only:
        print("Reference table audit passed")
        return
    if not args.predictions:
        parser.error("--predictions is required unless --reference-only is used")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    predictions = read_prediction_ledgers(args.predictions)
    per_label = per_label_metrics(predictions)
    uncertainty = per_label_uncertainty(
        predictions,
        bootstrap_replicates=args.bootstrap_replicates,
        permutation_replicates=args.permutation_replicates,
        confidence=args.confidence,
        seed=args.seed,
    )
    per_label = per_label.merge(
        uncertainty,
        on=["dataset", "regime", "family", "condition"],
        how="left",
        validate="one_to_one",
    )
    per_label["small_sample_flag"] = (
        per_label["n"].lt(args.small_sample_n)
        | per_label["positive"].lt(args.small_sample_positive)
        | per_label["negative"].lt(args.small_sample_negative)
    )
    summary = macro_summary(per_label)
    thresholds = tuple(
        int(value.strip())
        for value in args.positive_count_thresholds.split(",")
        if value.strip()
    )
    sensitivity = positive_count_sensitivity(per_label, thresholds)
    per_label.to_csv(output / "per_label_metrics.csv", index=False)
    summary.to_csv(output / "macro_summary.csv", index=False)
    sensitivity.to_csv(output / "positive_count_sensitivity.csv", index=False)

    reference_path = Path(args.reference) if args.reference else root / "tables" / "core_task_summary.csv"
    reference = pd.read_csv(reference_path)
    failures = compare_reference(summary, reference, tolerance=args.tolerance)
    report = [
        f"reference={reference_path}",
        f"tolerance={args.tolerance}",
        f"status={'FAIL' if failures else 'PASS'}",
    ]
    report.extend(f"- {failure}" for failure in failures)
    (output / "reference_comparison.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(
            "Reconstructed metrics differ from the reference table:\n- "
            + "\n- ".join(failures)
        )
    print(
        f"Wrote {len(per_label)} per-label rows, {len(summary)} summary rows, "
        f"uncertainty/sensitivity outputs, and a passing reference comparison"
    )


if __name__ == "__main__":
    main()
