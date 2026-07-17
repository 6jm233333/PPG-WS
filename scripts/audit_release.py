from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


PROHIBITED_TEXT = ("mcmed_adapted", "external_threshold_search", "OSFA-PPG")
PAIR_METRICS = ("F1", "AUPRC")
CANONICAL_MANUSCRIPT_FAMILIES = [
    "Cardiovascular",
    "Respiratory",
    "Infection/Sepsis",
    "Renal",
    "Metabolic/Electrolyte",
    "Neurological",
    "Gastrointestinal/Hepatobiliary",
    "Hematologic",
]
MANUSCRIPT_ACUTE_FAMILIES = CANONICAL_MANUSCRIPT_FAMILIES.copy()
MANUSCRIPT_CHRONIC_FAMILIES = CANONICAL_MANUSCRIPT_FAMILIES.copy()


def _unique_in_order(values: pd.Series) -> list[str]:
    return list(dict.fromkeys(values.astype(str).tolist()))


def _audit_runtime_matching(root: Path, failures: list[str]) -> None:
    sys.path.insert(0, str(root / "src"))
    from osfa_ppg.ledgers import ROW_KEYS, merge_prediction_frames

    expected_keys = {
        "sample_id",
        "dataset",
        "split",
        "condition",
        "regime",
        "family",
        "evidence_cutoff",
    }
    if set(ROW_KEYS) != expected_keys:
        failures.append("Paired-ledger exact-match keys are incomplete")
        return
    common = {
        "sample_id": ["audit-row"],
        "dataset": ["MC-MED"],
        "split": ["external_test"],
        "condition": ["audit_condition"],
        "regime": ["warning"],
        "family": ["Audit"],
        "evidence_cutoff": ["2026-01-01T00:00:00Z"],
        "y_true": [1],
    }
    ppg = pd.DataFrame(
        {**common, "ppg_probability": [0.8], "ppg_threshold": [0.5]}
    )
    ehr = pd.DataFrame(
        {**common, "ehr_probability": [0.7], "ehr_threshold": [0.5]}
    )
    ppg_provenance = {
        "modality": "PPG",
        "fit_dataset": "MIMIC-III",
        "selection_dataset": "MIMIC-III",
        "evaluation_dataset": "MC-MED",
        "frozen_for_external": True,
        "test_refit": False,
    }
    ehr_provenance = {
        "modality": "EHR",
        "fit_dataset": "MC-MED",
        "selection_dataset": "MC-MED",
        "evaluation_dataset": "MC-MED",
        "reference_type": "dataset_specific",
    }
    try:
        merge_prediction_frames(
            ppg,
            ehr,
            ppg_provenance=ppg_provenance,
            ehr_provenance=ehr_provenance,
        )
    except Exception as error:
        failures.append(f"Valid paired-ledger audit row was rejected: {error}")
    mismatch_values = {
        "sample_id": "different-row",
        "condition": "different-condition",
        "regime": "prognosis",
        "family": "Different family",
        "evidence_cutoff": "2026-01-02T00:00:00Z",
        "y_true": 0,
    }
    for column, value in mismatch_values.items():
        mismatched = ehr.copy()
        mismatched[column] = value
        try:
            merge_prediction_frames(
                ppg,
                mismatched,
                ppg_provenance=ppg_provenance,
                ehr_provenance=ehr_provenance,
            )
        except ValueError:
            pass
        else:
            failures.append(f"Paired-ledger matching does not reject {column} mismatch")

    bad_ppg = dict(ppg_provenance, fit_dataset="MC-MED")
    try:
        merge_prediction_frames(
            ppg, ehr, ppg_provenance=bad_ppg, ehr_provenance=ehr_provenance
        )
    except ValueError:
        pass
    else:
        failures.append("MC-MED PPG provenance accepts MC-MED fitting")
    bad_ppg = dict(ppg_provenance, selection_dataset="MC-MED")
    try:
        merge_prediction_frames(
            ppg, ehr, ppg_provenance=bad_ppg, ehr_provenance=ehr_provenance
        )
    except ValueError:
        pass
    else:
        failures.append("MC-MED PPG provenance accepts MC-MED selection")
    bad_ehr = dict(ehr_provenance, fit_dataset="MIMIC-III")
    try:
        merge_prediction_frames(
            ppg, ehr, ppg_provenance=ppg_provenance, ehr_provenance=bad_ehr
        )
    except ValueError:
        pass
    else:
        failures.append("MC-MED EHR provenance accepts cross-system fitting")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    failures: list[str] = []
    required_release_files = {
        ".dockerignore",
        ".github/workflows/ci.yml",
        ".gitignore",
        "LICENSE",
        "CITATION.cff",
        "DATA_ACCESS.md",
        "DATA_CONSTRUCTION.md",
        "ETHICS_AND_DATA_USE.md",
        "environment.yml",
        "Dockerfile",
        "metadata/ARCHIVING.md",
        "metadata/mcmed_ehr_table_provenance.json",
        "metadata/release_manifest.json",
        "scripts/import_ehr_reference.py",
    }
    for relative in sorted(required_release_files):
        if not (root / relative).is_file():
            failures.append(f"Missing release metadata: {relative}")

    release_manifest_path = root / "metadata" / "release_manifest.json"
    if release_manifest_path.is_file():
        release_manifest = json.loads(release_manifest_path.read_text(encoding="utf-8"))
        tree_rows = []
        for record in release_manifest.get("files", []):
            path = root / record["path"]
            if not path.is_file():
                failures.append(f"Release manifest file is missing: {record['path']}")
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != record["sha256"]:
                failures.append(f"Release manifest hash mismatch: {record['path']}")
            tree_rows.append(f"{record['path']} {record['sha256']}")
        tree_digest = hashlib.sha256("\n".join(tree_rows).encode()).hexdigest()
        if tree_digest != release_manifest.get("tree_sha256"):
            failures.append("Release manifest tree hash mismatch")
        if release_manifest.get("release") != "PPG-WS":
            failures.append("Release manifest does not use the submitted method name PPG-WS")

    config = yaml.safe_load((root / "configs" / "osfa_ppg.yaml").read_text())
    if config.get("protocol") != "PPG-WS":
        failures.append("PPG protocol name is not PPG-WS")
    if config["external_dataset"] != "MC-MED" or config["external_role"] != "frozen_external_test_only":
        failures.append("Frozen external PPG protocol is not explicit")
    if any(config["external_prohibitions"].values()):
        failures.append("An MC-MED PPG fitting or selection action is enabled")
    representation = config["representation"]
    if (
        representation.get("relative_formula") != "(z-z_ref)/(abs(z_ref)+epsilon)"
        or representation.get("relative_reference_beats") != 10
        or float(representation.get("relative_epsilon", 0.0)) <= 0.0
    ):
        failures.append("Full17 Relative-channel formula differs from the submitted manuscript")
    if config["model"].get("stage_channels") != [64, 128, 256, 512]:
        failures.append("ResNet1D stage widths differ from the submitted manuscript")
    chronic = config.get("chronic_status_selection", {})
    if chronic.get("base_channels") != [64]:
        failures.append("Chronic/status search must use base_channels=64 only")
    if (
        chronic.get("minimum_validation_specificity") != 0.2
        or chronic.get("seeds") != [42, 2026]
        or chronic.get("learning_rates") != [0.001, 0.0003]
        or chronic.get("dropouts") != [0.1, 0.3]
        or chronic.get("selection_order")
        != ["validation_F1", "validation_AUPRC", "validation_Specificity"]
    ):
        failures.append("Chronic/status specificity-constrained selection is incomplete")
    build_script = (root / "scripts" / "build_full17_tensors.py").read_text(encoding="utf-8")
    if "--subject-split-registry" not in build_script:
        failures.append("MIMIC-III global subject split registry is not enforced")
    training_script = (root / "src" / "osfa_ppg" / "training.py").read_text(encoding="utf-8")
    if training_script.count('"score_orientation": "positive_class_probability"') != 2:
        failures.append("PPG score orientation is not fixed as positive_class_probability")
    reporting = config.get("reporting", {})
    if reporting.get("delta") != "PPG_minus_EHR" or reporting.get("delta_datasets") != [
        "MIMIC-III",
        "MC-MED",
    ]:
        failures.append("Delta reporting is not PPG_minus_EHR for both datasets")

    ehr_config = yaml.safe_load((root / "configs" / "ehr_baselines.yaml").read_text())
    if (
        ehr_config.get("protocol") != "PPG-WS"
        or ehr_config.get("reference_datasets") != ["MIMIC-III", "MC-MED"]
        or ehr_config.get("evaluation_scope") != "dataset_specific_task_matched_reference"
        or ehr_config.get("cross_system_ehr_transfer") is not False
    ):
        failures.append("Structured-EHR references are not explicitly dataset-specific")
    if ehr_config.get("reporting_taxonomy", {}).get("acute", {}).get(
        "families"
    ) != MANUSCRIPT_ACUTE_FAMILIES:
        failures.append("Acute disease-family order differs from the manuscript")
    if ehr_config.get("reporting_taxonomy", {}).get("chronic_status", {}).get(
        "families"
    ) != MANUSCRIPT_CHRONIC_FAMILIES:
        failures.append("Chronic/status disease-family order differs from the manuscript")
    condition_overrides = ehr_config.get("condition_baseline_overrides", {})
    if condition_overrides.get("metastasis_to_brain") != "brain_metastasis":
        failures.append("Brain-metastasis comparator override is missing or incorrect")

    expected_ehr_keys = {
        "tiwari2020af",
        "bendavid2022resp",
        "adams2022trews",
        "tomasev2019aki",
        "klug2024strokeDynamic",
        "fast2023strokeOutcome",
        "zhou2024sic",
        "li2023brainMetastasis",
        "mantena2022hypoglycemia",
        "shung2020ugib",
    }
    observed_ehr_keys = {
        key
        for family in ehr_config["families"].values()
        for key in family["citation_keys"]
    }
    if observed_ehr_keys != expected_ehr_keys or ehr_config["cited_reference_count"] != 10:
        failures.append("Structured-EHR reference registry is inconsistent")

    for path in root.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        if path.suffix.lower() in {".npy", ".npz", ".pt", ".pth", ".parquet", ".pkl"}:
            failures.append(f"Restricted artifact committed: {path.relative_to(root)}")
        if "__pycache__" in path.parts or any(part.endswith(".egg-info") for part in path.parts):
            failures.append(f"Generated build artifact committed: {path.relative_to(root)}")
        if path.suffix.lower() in {".py", ".md", ".yaml", ".yml", ".json", ".txt", ".csv", ".cff", ".toml"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for token in PROHIBITED_TEXT:
                if token in text and path.name != "audit_release.py":
                    failures.append(f"Prohibited release text {token!r} in {path.relative_to(root)}")
            if re.search(r"(?<![A-Za-z])[A-Za-z]:[\\/]", text):
                failures.append(f"Possible local absolute path in {path.relative_to(root)}")

    taxonomy = pd.read_csv(root / "tables" / "disease_taxonomy.csv")
    acute = set(taxonomy.loc[taxonomy.label_space.eq("acute"), "disease_id"])
    chronic_labels = set(taxonomy.loc[taxonomy.label_space.eq("chronic_status"), "disease_id"])
    if len(acute) != 24 or len(chronic_labels) != 39:
        failures.append(f"Unexpected label counts: acute={len(acute)}, chronic={len(chronic_labels)}")
    if acute & chronic_labels:
        failures.append(f"Acute/chronic label overlap: {sorted(acute & chronic_labels)}")
    for label_space, expected in (
        ("acute", MANUSCRIPT_ACUTE_FAMILIES),
        ("chronic_status", MANUSCRIPT_CHRONIC_FAMILIES),
    ):
        rows = taxonomy.loc[taxonomy.label_space.eq(label_space)]
        if set(rows["family"].astype(str)) != set(expected):
            failures.append(f"{label_space} family taxonomy differs from the submitted manuscript")
        if _unique_in_order(rows["family"]) != expected:
            failures.append(f"{label_space} family order differs from the submitted manuscript")

    brain_metastasis = taxonomy.loc[taxonomy["disease_id"].eq("metastasis_to_brain")]
    if len(brain_metastasis) != 1:
        failures.append("Expected exactly one metastasis_to_brain taxonomy row")
    elif brain_metastasis.iloc[0]["family"] != "Neurological":
        failures.append("metastasis_to_brain must belong to Neurological")
    if "Oncologic" in set(taxonomy["family"].astype(str)):
        failures.append("Oncologic remains in the public reporting taxonomy")

    provenance_path = root / "metadata" / "mcmed_ehr_table_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("delta_definition") != "PPG_minus_EHR":
        failures.append("MC-MED table provenance has the wrong Delta definition")
    if provenance.get("sample_level_mcmed_ehr_predictions_in_release") is not False:
        failures.append("MC-MED table provenance overstates sample-level prediction availability")
    if provenance.get("mcmed_ehr_training_artifacts_in_release") is not False:
        failures.append("MC-MED table provenance overstates training-artifact availability")

    tables: dict[str, pd.DataFrame] = {}
    table_specs = (
        ("mcmed_external_warning.csv", 24, "acute", MANUSCRIPT_ACUTE_FAMILIES),
        ("mcmed_external_prognosis.csv", 24, "acute", MANUSCRIPT_ACUTE_FAMILIES),
        ("mcmed_external_chronic_status.csv", 39, "chronic_status", MANUSCRIPT_CHRONIC_FAMILIES),
    )
    required_pair_columns = {
        "PPG_F1",
        "EHR_F1",
        "Delta_F1",
        "PPG_AUPRC",
        "EHR_AUPRC",
        "Delta_AUPRC",
    }
    for name, expected_rows, label_space, expected_families in table_specs:
        table = pd.read_csv(root / "tables" / name)
        tables[name] = table
        if len(table) != expected_rows:
            failures.append(f"{name}: expected {expected_rows} rows, got {len(table)}")
        if set(table["evaluation_role"]) != {"frozen_external_test"}:
            failures.append(f"{name}: non-frozen PPG evaluation role")
        missing = sorted(required_pair_columns - set(table.columns))
        if missing or table[list(required_pair_columns & set(table.columns))].isna().any().any():
            failures.append(f"{name}: incomplete paired PPG/EHR fields: {missing}")
            continue
        if set(table["parameter_source"]) != {"MIMIC-III"} or set(table["threshold_source"]) != {
            "MIMIC_validation"
        } or set(table["test_refit"].astype(str).str.casefold()) != {"no"}:
            failures.append(f"{name}: MC-MED PPG does not retain MIMIC-III provenance")
        table_provenance = provenance["restored_tables"].get(f"tables/{name}", {})
        if any(table_provenance.get(field) != "MC-MED" for field in (
            "ehr_fit_dataset",
            "ehr_selection_dataset",
            "ehr_evaluation_dataset",
        )):
            failures.append(f"{name}: MC-MED EHR provenance is not dataset-specific")
        for metric in PAIR_METRICS:
            expected_delta = table[f"PPG_{metric}"].round(3) - table[f"EHR_{metric}"].round(3)
            if not np.allclose(table[f"Delta_{metric}"], expected_delta, atol=5e-12, rtol=0):
                failures.append(f"{name}: displayed Delta_{metric} is not PPG minus EHR")
        if set(table["family"].astype(str)) != set(expected_families):
            failures.append(f"{name}: family names differ from the submitted manuscript")
        if _unique_in_order(table["family"]) != expected_families:
            failures.append(f"{name}: family rows do not follow the manuscript order")
        if "Oncologic" in set(table["family"].astype(str)):
            failures.append(f"{name}: Oncologic remains in a public result table")
        if label_space == "chronic_status":
            brain_rows = table.loc[table["disease_id"].eq("metastasis_to_brain")]
            if len(brain_rows) != 1 or brain_rows.iloc[0]["family"] != "Neurological":
                failures.append(f"{name}: metastasis_to_brain is not Neurological")

    core = pd.read_csv(root / "tables" / "core_task_summary.csv")
    if len(core) != 6 or core[list(required_pair_columns)].isna().any().any():
        failures.append("core_task_summary.csv is not a complete six-row paired summary")
    for name, _, _, _ in table_specs:
        table = tables[name]
        regime = str(table["regime"].iloc[0])
        expected = core.loc[core.dataset.eq("MC-MED") & core.regime.eq(regime)].iloc[0]
        if int(expected["labels"]) != len(table) or int(expected["N"]) != int(table["n"].sum()) or int(
            expected["positive"]
        ) != int(table["positive"].sum()):
            failures.append(f"{name}: counts do not reproduce the MC-MED core summary")
        for metric in PAIR_METRICS:
            for prefix in ("PPG", "EHR", "Delta"):
                observed_mean = float(table[f"{prefix}_{metric}"].mean())
                if abs(observed_mean - float(expected[f"{prefix}_{metric}"])) > 5e-4:
                    failures.append(f"{name}: {prefix}_{metric} mean differs from Table A1")
                if prefix != "Delta":
                    observed_sd = float(table[f"{prefix}_{metric}"].std(ddof=1))
                    if abs(observed_sd - float(expected[f"{prefix}_{metric}_SD"])) > 7e-4:
                        failures.append(f"{name}: {prefix}_{metric} SD differs from Table A1")

    _audit_runtime_matching(root, failures)
    if failures:
        raise SystemExit("Release audit failed:\n- " + "\n- ".join(failures))
    print("Release audit passed")


if __name__ == "__main__":
    main()
