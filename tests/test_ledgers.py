import unittest

import pandas as pd

from osfa_ppg.ledgers import merge_prediction_frames


def prediction_frames(dataset="MIMIC-III"):
    split = "external_test" if dataset == "MC-MED" else "test"
    common = {
        "sample_id": ["a", "b"],
        "dataset": [dataset, dataset],
        "split": [split, split],
        "condition": ["label_a", "label_a"],
        "regime": ["warning", "warning"],
        "family": ["Renal", "Renal"],
        "evidence_cutoff": ["2026-01-01", "2026-01-02"],
        "y_true": [0, 1],
    }
    ppg = pd.DataFrame(
        {**common, "ppg_probability": [0.2, 0.8], "ppg_threshold": [0.5, 0.5]}
    )
    ehr = pd.DataFrame(
        {
            **common,
            "ehr_probability": [0.3, 0.7],
            "ehr_threshold": [0.5, 0.5],
            "subject_id": ["private_a", "private_b"],
        }
    )
    return ppg, ehr


def provenance(dataset="MIMIC-III"):
    return (
        {
            "modality": "PPG",
            "fit_dataset": "MIMIC-III",
            "selection_dataset": "MIMIC-III",
            "evaluation_dataset": dataset,
            "frozen_for_external": dataset == "MC-MED",
            "test_refit": False,
        },
        {
            "modality": "EHR",
            "fit_dataset": dataset,
            "selection_dataset": dataset,
            "evaluation_dataset": dataset,
            "reference_type": "dataset_specific",
        },
    )


class LedgerTests(unittest.TestCase):
    def test_release_merge_removes_linkage_and_direct_identifiers(self):
        ppg, ehr = prediction_frames()
        ppg_source, ehr_source = provenance()
        merged = merge_prediction_frames(
            ppg, ehr, ppg_provenance=ppg_source, ehr_provenance=ehr_source
        )
        self.assertNotIn("sample_id", merged)
        self.assertNotIn("subject_id", merged)
        self.assertEqual(len(merged), 2)

    def test_mismatched_targets_are_rejected(self):
        ppg, ehr = prediction_frames()
        ppg_source, ehr_source = provenance()
        ehr.loc[1, "y_true"] = 0
        with self.assertRaisesRegex(ValueError, "targets differ"):
            merge_prediction_frames(
                ppg, ehr, ppg_provenance=ppg_source, ehr_provenance=ehr_source
            )

    def test_evidence_cutoff_mismatch_is_rejected(self):
        ppg, ehr = prediction_frames()
        ppg_source, ehr_source = provenance()
        ehr.loc[1, "evidence_cutoff"] = "2026-02-01"
        with self.assertRaisesRegex(ValueError, "not identical"):
            merge_prediction_frames(
                ppg, ehr, ppg_provenance=ppg_source, ehr_provenance=ehr_source
            )

    def test_mcmed_dataset_specific_ehr_merge_is_supported(self):
        ppg, ehr = prediction_frames("MC-MED")
        ppg_source, ehr_source = provenance("MC-MED")
        merged = merge_prediction_frames(
            ppg, ehr, ppg_provenance=ppg_source, ehr_provenance=ehr_source
        )
        self.assertEqual(set(merged["ppg_fit_dataset"]), {"MIMIC-III"})
        self.assertEqual(set(merged["ehr_fit_dataset"]), {"MC-MED"})

    def test_cross_system_ehr_provenance_is_rejected(self):
        ppg, ehr = prediction_frames("MC-MED")
        ppg_source, ehr_source = provenance("MC-MED")
        ehr_source["fit_dataset"] = "MIMIC-III"
        with self.assertRaisesRegex(ValueError, "dataset-specific"):
            merge_prediction_frames(
                ppg, ehr, ppg_provenance=ppg_source, ehr_provenance=ehr_source
            )

    def test_mcmed_ppg_refit_is_rejected(self):
        ppg, ehr = prediction_frames("MC-MED")
        ppg_source, ehr_source = provenance("MC-MED")
        ppg_source["test_refit"] = True
        with self.assertRaisesRegex(ValueError, "frozen"):
            merge_prediction_frames(
                ppg, ehr, ppg_provenance=ppg_source, ehr_provenance=ehr_source
            )


if __name__ == "__main__":
    unittest.main()
