import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_full17_tensors import build_tensors, validate_manifest


def task_manifest(
    *,
    dataset="MIMIC-III",
    condition="aki",
    regime="warning",
    splits=("train", "val"),
):
    subjects = ["s1", "s2"]
    return pd.DataFrame(
        {
            "sample_id": [f"{condition}_a", f"{condition}_b"],
            "subject_id": subjects,
            "dataset": [dataset] * 2,
            "regime": [regime] * 2,
            "label": [condition] * 2,
            "family": ["Renal"] * 2,
            "y": [0, 1],
            "split": list(splits),
            "t0": ["2026-01-01 00:00:00"] * 2,
            "evidence_cutoff": ["2026-01-01 03:00:00"] * 2,
            "feature_window_end": ["2026-01-01 03:00:00"] * 2,
            "eligible": ["Y", "Y"],
            "exclusion_reason": ["", ""],
        }
    )


def split_registry():
    return pd.DataFrame(
        {
            "subject_id": ["s1", "s2", "extra_subject"],
            "split": ["train", "val", "test"],
        }
    )


class ConstructionTests(unittest.TestCase):
    def test_manifest_to_external_tensor(self):
        manifest = pd.DataFrame(
            {
                "sample_id": ["a", "b"],
                "subject_id": ["s1", "s2"],
                "dataset": ["MC-MED", "MC-MED"],
                "regime": ["warning", "warning"],
                "label": ["aki", "aki"],
                "family": ["Renal", "Renal"],
                "y": [0, 1],
                "split": ["external_test", "external_test"],
                "t0": ["2026-01-01 00:00:00"] * 2,
                "evidence_cutoff": ["2026-01-01 03:00:00"] * 2,
                "feature_window_end": ["2026-01-01 03:00:00"] * 2,
                "eligible": ["Y", "Y"],
                "exclusion_reason": ["", ""],
            }
        )
        beat_rows = []
        for sample_id in ("a", "b"):
            for index in range(12):
                beat_rows.append(
                    {
                        "sample_id": sample_id,
                        "beat_order": index,
                        "T_pi": 0.8 + index * 0.001,
                        "T_sp": 0.25 + index * 0.001,
                        "A_on": 0.1,
                        "A_sp": 1.0 + index * 0.01,
                        "A_off": 0.2,
                        "T_u": 0.08,
                        "T_v": 0.35,
                        "T_a": 0.05,
                        "T_b": 0.12,
                        "T_c": 0.20,
                    }
                )
        arrays = build_tensors(pd.DataFrame(beat_rows), validate_manifest(manifest))
        self.assertEqual(arrays["x"].shape, (2, 500, 17))
        np.testing.assert_array_equal(arrays["y"], [0, 1])

    def test_temporal_leakage_is_rejected(self):
        manifest = pd.DataFrame(
            {
                "sample_id": ["a"],
                "subject_id": ["s1"],
                "dataset": ["MC-MED"],
                "regime": ["warning"],
                "label": ["aki"],
                "family": ["Renal"],
                "y": [1],
                "split": ["external_test"],
                "t0": ["2026-01-01 00:00:00"],
                "evidence_cutoff": ["2026-01-01 03:00:00"],
                "feature_window_end": ["2026-01-01 03:01:00"],
                "eligible": ["Y"],
                "exclusion_reason": [""],
            }
        )
        with self.assertRaisesRegex(ValueError, "Temporal leakage"):
            validate_manifest(manifest)

    def test_matching_global_subject_split_registry_passes(self):
        validated = validate_manifest(task_manifest(), split_registry())
        self.assertEqual(validated["split"].tolist(), ["train", "val"])

    def test_registry_missing_manifest_subject_fails(self):
        registry = split_registry().loc[lambda data: data["subject_id"].ne("s2")]
        with self.assertRaisesRegex(ValueError, "missing from the split registry"):
            validate_manifest(task_manifest(), registry)

    def test_duplicate_registry_subject_fails(self):
        registry = pd.concat([split_registry(), split_registry().iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            validate_manifest(task_manifest(), registry)

    def test_invalid_registry_split_fails(self):
        registry = split_registry()
        registry.loc[0, "split"] = "development"
        with self.assertRaisesRegex(ValueError, "invalid split"):
            validate_manifest(task_manifest(), registry)

    def test_manifest_registry_split_mismatch_fails(self):
        manifest = task_manifest(splits=("val", "val"))
        with self.assertRaisesRegex(ValueError, "does not match the global registry"):
            validate_manifest(manifest, split_registry())

    def test_separate_tasks_share_one_global_registry(self):
        registry = split_registry()
        warning = validate_manifest(task_manifest(condition="aki"), registry)
        chronic = validate_manifest(
            task_manifest(condition="ckd", regime="chronic_status"),
            registry,
        )
        self.assertEqual(warning[["subject_id", "split"]].values.tolist(), chronic[["subject_id", "split"]].values.tolist())
        conflicting = task_manifest(
            condition="ckd",
            regime="chronic_status",
            splits=("test", "val"),
        )
        with self.assertRaisesRegex(ValueError, "does not match the global registry"):
            validate_manifest(conflicting, registry)

    def test_mcmed_remains_external_test_only_without_registry(self):
        manifest = task_manifest(
            dataset="MC-MED",
            splits=("external_test", "external_test"),
        )
        validated = validate_manifest(manifest)
        self.assertEqual(set(validated["split"]), {"external_test"})
        manifest.loc[0, "split"] = "test"
        with self.assertRaisesRegex(ValueError, "must be external_test"):
            validate_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
