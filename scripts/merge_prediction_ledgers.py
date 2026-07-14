from __future__ import annotations

import argparse
from pathlib import Path

from osfa_ppg.ledgers import merge_prediction_outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge matched PPG and EHR outputs into a table-reconstruction ledger"
    )
    parser.add_argument("--ppg", required=True, help="PPG prediction CSV or directory")
    parser.add_argument("--ehr", required=True, help="EHR prediction CSV or directory")
    parser.add_argument(
        "--ppg-provenance",
        required=True,
        help="JSON provenance for the PPG predictions",
    )
    parser.add_argument(
        "--ehr-provenance",
        required=True,
        help="JSON provenance for the dataset-specific EHR predictions",
    )
    parser.add_argument("--output", required=True, help="Output ledger CSV")
    parser.add_argument(
        "--keep-sample-id",
        action="store_true",
        help="Keep the linkage key for authorized local auditing; omit for a release ledger",
    )
    args = parser.parse_args()

    ledger = merge_prediction_outputs(
        args.ppg,
        args.ehr,
        ppg_provenance_path=args.ppg_provenance,
        ehr_provenance_path=args.ehr_provenance,
        keep_sample_id=args.keep_sample_id,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(output, index=False)
    mode = "local audit" if args.keep_sample_id else "de-identified release"
    print(f"Wrote {len(ledger)} matched rows to {output} ({mode} ledger)")


if __name__ == "__main__":
    main()
