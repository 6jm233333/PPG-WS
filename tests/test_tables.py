import tempfile
import unittest
from pathlib import Path

import pandas as pd

from osfa_ppg.statistics import per_label_uncertainty, positive_count_sensitivity
from osfa_ppg.tables import (
    compare_reference,
    macro_summary,
    per_label_metrics,
    read_prediction_ledgers,
)


def ledger(dataset="MIMIC-III"):
    split = "external_test" if dataset == "MC-MED" else "test"
    return pd.DataFrame(
        {
            "dataset": [dataset] * 4,
            "split": [split] * 4,
            "regime": ["warning"] * 4,
            "family": ["Renal"] * 4,
            "condition": ["aki"] * 4,
            "evidence_cutoff": [f"2026-01-0{x}" for x in range(1, 5)],
            "y_true": [0, 0, 1, 1],
            "ppg_probability": [0.1, 0.2, 0.8, 0.9],
            "ehr_probability": [0.6, 0.4, 0.7, 0.3],
            "ppg_threshold": [0.5] * 4,
            "ehr_threshold": [0.5] * 4,
            "ppg_fit_dataset": ["MIMIC-III"] * 4,
            "ppg_selection_dataset": ["MIMIC-III"] * 4,
            "ppg_evaluation_dataset": [dataset] * 4,
            "ppg_test_refit": [False] * 4,
            "ehr_fit_dataset": [dataset] * 4,
            "ehr_selection_dataset": [dataset] * 4,
            "ehr_evaluation_dataset": [dataset] * 4,
            "ehr_reference_type": ["dataset_specific"] * 4,
        }
    )


class TableTests(unittest.TestCase):
    def test_reference_comparison_checks_counts_and_metrics(self):
        summary = macro_summary(per_label_metrics(ledger()))
        reference = pd.DataFrame(
            [
                {
                    "dataset": "MIMIC-III",
                    "regime": "warning",
                    "labels": 1,
                    "N": 4,
                    "positive": 2,
                    "PPG_F1": 1.0,
                    "EHR_F1": 0.5,
                    "PPG_AUPRC": 1.0,
                    "EHR_AUPRC": 0.75,
                }
            ]
        )
        self.assertEqual(compare_reference(summary, reference, tolerance=1e-12), [])
        reference.loc[0, "N"] = 5
        self.assertTrue(compare_reference(summary, reference, tolerance=1e-12))

    def test_uncertainty_and_sensitivity_are_emitted(self):
        data = ledger()
        uncertainty = per_label_uncertainty(
            data, bootstrap_replicates=20, permutation_replicates=20, seed=7
        )
        self.assertIn("Delta_AUPRC_CI_low", uncertainty)
        self.assertIn("Delta_F1_paired_permutation_p", uncertainty)
        sensitivity = positive_count_sensitivity(per_label_metrics(data), (1, 3))
        self.assertEqual(sensitivity["labels_retained"].tolist(), [1, 0])

    def test_mcmed_is_paired_with_dataset_specific_ehr(self):
        data = ledger("MC-MED")
        per_label = per_label_metrics(data)
        self.assertIn("EHR_F1", per_label)
        self.assertIn("Delta_AUPRC", per_label)
        uncertainty = per_label_uncertainty(
            data, bootstrap_replicates=10, permutation_replicates=10, seed=7
        )
        self.assertIn("Delta_AUPRC_CI_low", uncertainty)
        self.assertIn("Delta_F1_paired_permutation_p", uncertainty)

    def test_ledger_reader_rejects_cross_system_ehr_origin(self):
        data = ledger("MC-MED")
        data["ehr_fit_dataset"] = "MIMIC-III"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.csv"
            data.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                read_prediction_ledgers(path)


if __name__ == "__main__":
    unittest.main()
