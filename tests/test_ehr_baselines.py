import unittest
from pathlib import Path

import pandas as pd

from osfa_ppg.ehr_baselines import (
    assert_same_rows,
    build_model_pipeline,
    load_baseline_specs,
    validate_development_frame,
)


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ehr_baselines.yaml"
TAXONOMY = Path(__file__).resolve().parents[1] / "tables" / "disease_taxonomy.csv"

CANONICAL_FAMILIES = [
    "Cardiovascular",
    "Respiratory",
    "Infection/Sepsis",
    "Renal",
    "Metabolic/Electrolyte",
    "Neurological",
    "Gastrointestinal/Hepatobiliary",
    "Hematologic",
]


class EHRBaselineTests(unittest.TestCase):
    def test_reference_registry_matches_the_released_citation_keys(self):
        config, specs = load_baseline_specs(CONFIG)
        observed = {
            key
            for spec in specs.values()
            for key in spec.citation_keys
        }
        expected = {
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
        self.assertEqual(config["cited_reference_count"], 10)
        self.assertEqual(observed, expected)
        self.assertEqual(specs["digestive_hepatobiliary"].citation_keys, ("shung2020ugib",))
        self.assertEqual(specs["metabolic_electrolyte"].citation_keys, ("mantena2022hypoglycemia",))

    def test_reporting_taxonomy_matches_manuscript_order(self):
        config, _ = load_baseline_specs(CONFIG)
        taxonomy = pd.read_csv(TAXONOMY)

        self.assertEqual(
            config["reporting_taxonomy"]["acute"]["families"],
            CANONICAL_FAMILIES,
        )
        self.assertEqual(
            config["reporting_taxonomy"]["chronic_status"]["families"],
            CANONICAL_FAMILIES,
        )

        for label_space in ("acute", "chronic_status"):
            rows = taxonomy.loc[taxonomy["label_space"].eq(label_space)]
            observed_order = list(dict.fromkeys(rows["family"].astype(str)))
            self.assertEqual(observed_order, CANONICAL_FAMILIES)
            self.assertEqual(set(rows["family"]), set(CANONICAL_FAMILIES))

    def test_brain_metastasis_is_neurological_with_dedicated_comparator(self):
        config, specs = load_baseline_specs(CONFIG)
        taxonomy = pd.read_csv(TAXONOMY)

        row = taxonomy.loc[taxonomy["disease_id"].eq("metastasis_to_brain")]
        self.assertEqual(len(row), 1)
        self.assertEqual(row.iloc[0]["family"], "Neurological")
        self.assertNotIn("Oncologic", set(taxonomy["family"].astype(str)))

        self.assertEqual(
            config["condition_baseline_overrides"]["metastasis_to_brain"],
            "brain_metastasis",
        )
        self.assertIn("brain_metastasis", specs)
        self.assertEqual(
            specs["brain_metastasis"].citation_keys,
            ("li2023brainMetastasis",),
        )

    def test_subject_split_leakage_is_rejected(self):
        frame = pd.DataFrame(
            {
                "sample_id": ["a", "b", "c"],
                "subject_id": ["same", "same", "other"],
                "split": ["train", "val", "test"],
                "y": [0, 1, 0],
                "family": ["Renal"] * 3,
                "condition": ["aki"] * 3,
                "regime": ["warning"] * 3,
                "evidence_cutoff": ["warning_index"] * 3,
                "feature_window_end": ["2025-01-01"] * 3,
                "index_time": ["2025-01-02"] * 3,
            }
        )
        with self.assertRaisesRegex(ValueError, "Subject leakage"):
            validate_development_frame(frame, list(frame.columns))

    def test_matched_rows_are_exact(self):
        frame = pd.DataFrame(
            {
                "sample_id": ["a", "b"],
                "y": [0, 1],
                "split": ["test", "test"],
                "condition": ["aki", "aki"],
                "regime": ["warning", "warning"],
                "family": ["Renal", "Renal"],
                "evidence_cutoff": ["t0", "t0"],
            }
        )
        assert_same_rows(frame, frame.copy())
        changed = frame.copy()
        changed.loc[1, "evidence_cutoff"] = "t1"
        with self.assertRaisesRegex(ValueError, "not identical"):
            assert_same_rows(frame, changed)

    def test_ehr_features_after_common_evidence_cutoff_are_rejected(self):
        frame = pd.DataFrame(
            {
                "sample_id": ["a", "b", "c"],
                "subject_id": ["s1", "s2", "s3"],
                "split": ["train", "val", "test"],
                "y": [0, 1, 0],
                "family": ["Renal"] * 3,
                "condition": ["aki"] * 3,
                "regime": ["warning"] * 3,
                "evidence_cutoff": ["2025-01-01 03:00:00"] * 3,
                "feature_window_end": ["2025-01-01 03:01:00"] * 3,
                "index_time": ["2025-01-01 04:00:00"] * 3,
            }
        )
        with self.assertRaisesRegex(ValueError, "Post-cutoff"):
            validate_development_frame(frame, list(frame.columns))

    def test_all_configured_model_recipes_are_implemented(self):
        _, specs = load_baseline_specs(CONFIG)
        recipes = {name for spec in specs.values() for name in spec.candidate_models}
        for recipe in recipes:
            model = build_model_pipeline(recipe, ["age"], ["sex"], seed=42)
            self.assertEqual(model.steps[-1][0], "model")


if __name__ == "__main__":
    unittest.main()
