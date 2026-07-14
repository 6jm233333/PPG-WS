from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from osfa_ppg.io import save_json
from osfa_ppg.ledgers import merge_prediction_outputs, read_provenance


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and import a restricted, dataset-specific EHR prediction ledger "
            "against the corresponding PPG evaluation rows"
        )
    )
    parser.add_argument("--ppg", required=True, help="Matched PPG prediction CSV or directory")
    parser.add_argument("--ehr", required=True, help="Restricted EHR prediction CSV or directory")
    parser.add_argument("--ppg-provenance", required=True)
    parser.add_argument("--ehr-provenance", required=True)
    parser.add_argument("--output", required=True, help="Normalized verified EHR ledger CSV")
    args = parser.parse_args()

    ehr_source = Path(args.ehr)
    if not ehr_source.is_file():
        raise ValueError("Verified imports require one explicit EHR prediction CSV")
    merged = merge_prediction_outputs(
        args.ppg,
        args.ehr,
        ppg_provenance_path=args.ppg_provenance,
        ehr_provenance_path=args.ehr_provenance,
        keep_sample_id=True,
    )
    columns = [
        "sample_id",
        "dataset",
        "split",
        "condition",
        "regime",
        "family",
        "evidence_cutoff",
        "y_true",
        "ehr_probability",
        "ehr_threshold",
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.loc[:, columns].to_csv(output, index=False)
    provenance = read_provenance(args.ehr_provenance)
    provenance.update(
        {
            "verified_import": True,
            "matched_row_count": int(len(merged)),
            "source_sha256": hashlib.sha256(ehr_source.read_bytes()).hexdigest(),
        }
    )
    save_json(output.with_suffix(".provenance.json"), provenance)
    print(f"Imported {len(merged)} exactly matched dataset-specific EHR rows to {output}")


if __name__ == "__main__":
    main()
