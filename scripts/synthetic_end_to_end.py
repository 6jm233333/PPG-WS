from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def write_synthetic_predictions(root: Path, dataset: str) -> tuple[Path, Path, Path, Path]:
    split = "external_test" if dataset == "MC-MED" else "test"
    ppg_rows = []
    ehr_rows = []
    for condition in ("synthetic_a", "synthetic_b"):
        common = {
            "sample_id": [f"{dataset}_{condition}_{index}" for index in range(4)],
            "dataset": [dataset] * 4,
            "split": [split] * 4,
            "condition": [condition] * 4,
            "regime": ["warning"] * 4,
            "family": ["Synthetic"] * 4,
            "evidence_cutoff": [f"2026-01-0{index + 1}" for index in range(4)],
            "y_true": [0, 0, 1, 1],
        }
        ppg_rows.append(
            pd.DataFrame(
                {
                    **common,
                    "ppg_probability": [0.1, 0.2, 0.8, 0.9],
                    "ppg_threshold": [0.5] * 4,
                }
            )
        )
        ehr_rows.append(
            pd.DataFrame(
                {
                    **common,
                    "ehr_probability": [0.6, 0.4, 0.7, 0.3],
                    "ehr_threshold": [0.5] * 4,
                }
            )
        )
    prefix = dataset.lower().replace("-", "_")
    ppg_path = root / f"{prefix}_ppg.csv"
    ehr_path = root / f"{prefix}_ehr.csv"
    pd.concat(ppg_rows, ignore_index=True).to_csv(ppg_path, index=False)
    pd.concat(ehr_rows, ignore_index=True).to_csv(ehr_path, index=False)
    ppg_provenance = root / f"{prefix}_ppg.provenance.json"
    ehr_provenance = root / f"{prefix}_ehr.provenance.json"
    ppg_provenance.write_text(
        json.dumps(
            {
                "method": "PPG-WS",
                "modality": "PPG",
                "fit_dataset": "MIMIC-III",
                "selection_dataset": "MIMIC-III",
                "evaluation_dataset": dataset,
                "frozen_for_external": dataset == "MC-MED",
                "test_refit": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ehr_provenance.write_text(
        json.dumps(
            {
                "method": "PPG-WS",
                "modality": "EHR",
                "fit_dataset": dataset,
                "selection_dataset": dataset,
                "evaluation_dataset": dataset,
                "reference_type": "dataset_specific",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ppg_path, ehr_path, ppg_provenance, ehr_provenance


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the prediction-to-table pipeline on synthetic rows")
    parser.add_argument("--output", default="synthetic_e2e_output")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    output = Path(args.output).resolve()
    inputs = output / "inputs"
    ledger_dir = output / "ledgers"
    tables_dir = output / "tables"
    for directory in (inputs, ledger_dir, tables_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for dataset in ("MIMIC-III", "MC-MED"):
        ppg, ehr, ppg_source, ehr_source = write_synthetic_predictions(inputs, dataset)
        if dataset == "MC-MED":
            imported = inputs / "mc_med_ehr_verified.csv"
            subprocess.run(
                [
                    sys.executable,
                    str(root / "scripts" / "import_ehr_reference.py"),
                    "--ppg",
                    str(ppg),
                    "--ehr",
                    str(ehr),
                    "--ppg-provenance",
                    str(ppg_source),
                    "--ehr-provenance",
                    str(ehr_source),
                    "--output",
                    str(imported),
                ],
                check=True,
                cwd=root,
            )
            ehr = imported
            ehr_source = imported.with_suffix(".provenance.json")
        ledger = ledger_dir / f"{dataset.lower().replace('-', '_')}.csv"
        subprocess.run(
            [
                sys.executable,
                str(root / "scripts" / "merge_prediction_ledgers.py"),
                "--ppg",
                str(ppg),
                "--ehr",
                str(ehr),
                "--ppg-provenance",
                str(ppg_source),
                "--ehr-provenance",
                str(ehr_source),
                "--output",
                str(ledger),
            ],
            check=True,
            cwd=root,
        )
        released = pd.read_csv(ledger)
        if "sample_id" in released or len(released) != 8:
            raise RuntimeError(f"Synthetic {dataset} merge did not produce eight de-identified rows")

    reference = output / "synthetic_reference.csv"
    pd.DataFrame(
        [
            {
                "dataset": dataset,
                "evaluation_role": (
                    "internal_heldout" if dataset == "MIMIC-III" else "frozen_external_test"
                ),
                "regime": "warning",
                "labels": 2,
                "N": 8,
                "positive": 4,
                "EHR_F1": 0.5,
                "PPG_F1": 1.0,
                "EHR_AUPRC": 0.75,
                "PPG_AUPRC": 1.0,
            }
            for dataset in ("MIMIC-III", "MC-MED")
        ]
    ).to_csv(reference, index=False)
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "rebuild_tables.py"),
            "--predictions",
            str(ledger_dir),
            "--reference",
            str(reference),
            "--output",
            str(tables_dir),
            "--bootstrap-replicates",
            "50",
            "--permutation-replicates",
            "50",
            "--tolerance",
            "1e-12",
        ],
        check=True,
        cwd=root,
    )
    report = (tables_dir / "reference_comparison.txt").read_text(encoding="utf-8")
    required = {
        "per_label_metrics.csv",
        "macro_summary.csv",
        "positive_count_sensitivity.csv",
        "reference_comparison.txt",
    }
    if "status=PASS" not in report or not required.issubset(
        {path.name for path in tables_dir.iterdir()}
    ):
        raise RuntimeError("Synthetic table reconstruction did not complete")
    print(f"Synthetic paired MIMIC-III and MC-MED pipeline passed: {output}")


if __name__ == "__main__":
    main()
