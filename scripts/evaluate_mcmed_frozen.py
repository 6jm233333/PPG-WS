from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from osfa_ppg.io import load_external_npz, load_json, load_preprocessor, save_json
from osfa_ppg.metrics import binary_metrics
from osfa_ppg.models import resnet1d18
from osfa_ppg.protocol import FrozenExternalProtocol
from osfa_ppg.training import predict


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only frozen evaluation on MC-MED")
    parser.add_argument("--data", required=True, help="External NPZ with x_test/y_test only")
    parser.add_argument(
        "--row-manifest",
        required=True,
        help=(
            "Matched external rows with sample_id, y, condition, regime, family, "
            "and evidence_cutoff in NPZ order"
        ),
    )
    parser.add_argument("--artifacts", required=True, help="Frozen MIMIC artifact directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    protocol = FrozenExternalProtocol()
    protocol.assert_external_dataset("MC-MED")
    protocol.validate_external_npz(args.data)
    protocol.assert_frozen_artifacts(args.artifacts)

    artifacts = Path(args.artifacts)
    manifest = load_json(artifacts / "manifest.json")
    if manifest.get("development_dataset") != "MIMIC-III":
        raise RuntimeError("Checkpoint provenance is not MIMIC-III")
    selection = load_json(artifacts / "selection.json")
    threshold = float(selection["operating_threshold"])
    preprocessor = load_preprocessor(artifacts / "preprocessor.json")
    x, y = load_external_npz(args.data)
    rows = pd.read_csv(args.row_manifest, low_memory=False)
    if "condition" not in rows and "label" in rows:
        rows["condition"] = rows["label"]
    missing = sorted(
        {"sample_id", "y", "condition", "regime", "family", "evidence_cutoff"}
        - set(rows.columns)
    )
    if missing:
        raise ValueError(f"Row manifest is missing columns: {missing}")
    if len(rows) != len(y) or not (rows["y"].to_numpy(int) == y).all():
        raise ValueError("Row manifest order or targets do not match external NPZ")
    if rows["sample_id"].astype(str).duplicated().any():
        raise ValueError("External row manifest contains duplicate sample_id values")
    if (
        set(rows["condition"].astype(str)) != {str(manifest["condition"])}
        or set(rows["regime"].astype(str)) != {str(manifest["regime"])}
        or set(rows["family"].astype(str)) != {str(manifest["family"])}
    ):
        raise ValueError("External condition/regime/family do not match the frozen PPG manifest")
    if rows["evidence_cutoff"].isna().any():
        raise ValueError("External row manifest contains a missing evidence_cutoff")
    x = preprocessor.transform(x)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    model_parameters = manifest.get("model_parameters", {"base_channels": 64, "dropout": 0.1})
    model = resnet1d18(
        base_channels=int(model_parameters["base_channels"]),
        dropout=float(model_parameters["dropout"]),
    )
    model.load_state_dict(torch.load(artifacts / "model.pt", map_location="cpu", weights_only=True))
    probability = predict(model.to(device), x, args.batch_size, device)
    metrics = binary_metrics(y, probability, threshold)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "sample_id": rows["sample_id"].astype(str),
            "dataset": "MC-MED",
            "split": "external_test",
            "regime": manifest["regime"],
            "family": manifest["family"],
            "condition": manifest["condition"],
            "evidence_cutoff": rows["evidence_cutoff"].astype(str),
            "y_true": y,
            "ppg_probability": probability,
            "ppg_threshold": threshold,
        }
    ).to_csv(output, index=False)
    save_json(output.with_suffix(".metrics.json"), metrics)
    save_json(
        output.with_suffix(".provenance.json"),
        {
            "method": "PPG-WS",
            "modality": "PPG",
            "fit_dataset": "MIMIC-III",
            "selection_dataset": "MIMIC-III",
            "evaluation_dataset": "MC-MED",
            "frozen_for_external": True,
            "test_refit": False,
        },
    )


if __name__ == "__main__":
    main()
