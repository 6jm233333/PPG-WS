from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from osfa_ppg.features import TensorPreprocessor
from osfa_ppg.io import load_training_npz, save_json, save_preprocessor, set_seed
from osfa_ppg.metrics import binary_metrics
from osfa_ppg.protocol import FrozenExternalProtocol
from osfa_ppg.training import fit_chronic_status_model, fit_label_model, predict


def _tuple(value: str, cast):
    return tuple(cast(item.strip()) for item in value.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit one Full17 ResNet1D label model on MIMIC-III only")
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--row-manifest",
        required=True,
        help=(
            "Matched rows with sample_id, y, split, condition, regime, family, "
            "and evidence_cutoff in NPZ split order"
        ),
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--regime", required=True, choices=["warning", "prognosis", "chronic_status"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--chronic-seeds", default="42,2026")
    parser.add_argument("--chronic-learning-rates", default="0.001,0.0003")
    parser.add_argument("--chronic-dropouts", default="0.1,0.3")
    parser.add_argument("--chronic-minimum-specificity", type=float, default=0.20)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    FrozenExternalProtocol().assert_fit_dataset("MIMIC-III")
    set_seed(args.seed)
    arrays = load_training_npz(args.data)
    rows = pd.read_csv(args.row_manifest, low_memory=False)
    if "condition" not in rows and "label" in rows:
        rows["condition"] = rows["label"]
    missing = sorted(
        {"sample_id", "y", "split", "condition", "regime", "family", "evidence_cutoff"}
        - set(rows.columns)
    )
    if missing:
        raise ValueError(f"Row manifest is missing columns: {missing}")
    if rows["sample_id"].astype(str).duplicated().any():
        raise ValueError("Row manifest contains duplicate sample_id values")
    if (
        set(rows["condition"].astype(str)) != {args.label}
        or set(rows["regime"].astype(str)) != {args.regime}
        or set(rows["family"].astype(str)) != {args.family}
    ):
        raise ValueError("CLI condition/regime/family do not match the PPG row manifest")
    if rows["evidence_cutoff"].isna().any():
        raise ValueError("PPG row manifest contains a missing evidence_cutoff")
    for split in ("train", "val", "test"):
        split_rows = rows.loc[rows["split"].eq(split)]
        split_y = arrays[f"y_{split}"]
        if len(split_rows) != len(split_y) or not (split_rows["y"].to_numpy(int) == split_y).all():
            raise ValueError(f"Row manifest order or targets do not match NPZ {split} arrays")
    preprocessor = TensorPreprocessor.fit(arrays["x_train"])
    x_train = preprocessor.transform(arrays["x_train"])
    x_val = preprocessor.transform(arrays["x_val"])
    x_test = preprocessor.transform(arrays["x_test"])

    if args.regime == "chronic_status":
        epochs = args.epochs if args.epochs is not None else 18
        patience = args.patience if args.patience is not None else 4
        batch_size = args.batch_size if args.batch_size is not None else 64
        model, selection = fit_chronic_status_model(
            x_train,
            arrays["y_train"],
            x_val,
            arrays["y_val"],
            seeds=_tuple(args.chronic_seeds, int),
            base_channels=(64,),
            learning_rates=_tuple(args.chronic_learning_rates, float),
            dropouts=_tuple(args.chronic_dropouts, float),
            minimum_specificity=args.chronic_minimum_specificity,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            weight_decay=args.weight_decay,
            device=args.device,
        )
        model_parameters = {
            "base_channels": int(selection["selected"]["base_channels"]),
            "dropout": float(selection["selected"]["dropout"]),
        }
        selected_seed = int(selection["selected"]["seed"])
    else:
        epochs = args.epochs if args.epochs is not None else 200
        patience = args.patience if args.patience is not None else 20
        batch_size = args.batch_size if args.batch_size is not None else 32
        model, selection = fit_label_model(
            x_train,
            arrays["y_train"],
            x_val,
            arrays["y_val"],
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            device=args.device,
        )
        model_parameters = {"base_channels": 64, "dropout": 0.1}
        selected_seed = args.seed
    threshold = float(selection["operating_threshold"])
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    probability = predict(model.to(device), x_test, batch_size, device)
    metrics = binary_metrics(arrays["y_test"], probability, threshold)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), output / "model.pt")
    save_preprocessor(output / "preprocessor.json", preprocessor)
    save_json(output / "selection.json", selection)
    save_json(
        output / "manifest.json",
        {
            "method": "PPG-WS",
            "development_dataset": "MIMIC-III",
            "external_dataset": "MC-MED",
            "label": args.label,
            "condition": args.label,
            "family": args.family,
            "regime": args.regime,
            "seed": selected_seed,
            "input_shape": [500, 17],
            "model": "ResNet1D-18-style",
            "model_parameters": model_parameters,
            "fit_dataset": "MIMIC-III",
            "selection_dataset": "MIMIC-III",
            "selection_protocol": selection.get("selection_protocol", "acute_validation_AUPRC"),
            "test_used_for_selection": False,
        },
    )
    save_json(output / "mimic_test_metrics.json", metrics)
    test_rows = rows.loc[rows["split"].eq("test")]
    pd.DataFrame(
        {
            "sample_id": test_rows["sample_id"].astype(str),
            "dataset": "MIMIC-III",
            "split": "test",
            "regime": args.regime,
            "family": args.family,
            "condition": args.label,
            "evidence_cutoff": test_rows["evidence_cutoff"].astype(str),
            "label": args.label,
            "y_true": arrays["y_test"],
            "ppg_probability": probability,
            "ppg_threshold": threshold,
        }
    ).to_csv(
        output / "mimic_test_predictions.csv", index=False
    )
    save_json(
        output / "mimic_test_predictions.provenance.json",
        {
            "method": "PPG-WS",
            "modality": "PPG",
            "fit_dataset": "MIMIC-III",
            "selection_dataset": "MIMIC-III",
            "evaluation_dataset": "MIMIC-III",
            "frozen_for_external": False,
            "test_refit": False,
        },
    )


if __name__ == "__main__":
    main()
