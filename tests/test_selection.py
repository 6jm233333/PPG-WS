import unittest
from unittest.mock import patch

import numpy as np
import torch

from osfa_ppg.metrics import select_chronic_threshold
from osfa_ppg.training import fit_chronic_status_model


class ChronicSelectionTests(unittest.TestCase):
    def test_minimum_specificity_is_enforced(self):
        y = np.array([0, 0, 0, 0, 1, 1])
        probability = np.array([0.1, 0.2, 0.6, 0.7, 0.65, 0.9])
        threshold, metrics = select_chronic_threshold(y, probability, 0.75)
        self.assertGreaterEqual(metrics["Specificity"], 0.75)
        self.assertGreaterEqual(threshold, 0.6)

    def test_validation_f1_precedes_auprc_and_specificity(self):
        y = np.array([0, 0, 1, 1])
        probability = np.array([0.1, 0.4, 0.6, 0.9])
        _, metrics = select_chronic_threshold(y, probability, 0.2)
        self.assertEqual(metrics["F1"], 1.0)

    def test_submitted_stage_width_rejects_base_channels_32(self):
        x = np.empty((0, 500, 17), dtype=np.float32)
        y = np.empty(0, dtype=int)
        with self.assertRaisesRegex(ValueError, "base_channels=64"):
            fit_chronic_status_model(x, y, x, y, base_channels=(32,))

    def test_one_prespecified_floor_is_used_once_per_epoch(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(1, 1)

            def forward(self, x):
                return self.linear(x.mean(dim=(1, 2), keepdim=False).unsqueeze(1))

        x = np.array([[[0.0]], [[1.0]], [[0.2]], [[0.8]]], dtype=np.float32)
        y = np.array([0, 1, 0, 1])
        metrics = {"F1": 0.5, "AUPRC": 0.6, "Specificity": 0.7}
        with patch(
            "osfa_ppg.training.resnet1d18",
            side_effect=lambda **_: TinyModel(),
        ), patch(
            "osfa_ppg.training.select_chronic_threshold",
            return_value=(0.4, metrics),
        ) as threshold_search:
            _, selection = fit_chronic_status_model(
                x,
                y,
                x,
                y,
                seeds=(42,),
                learning_rates=(1e-3,),
                dropouts=(0.1,),
                minimum_specificity=0.20,
                epochs=1,
                patience=1,
                batch_size=4,
                device="cpu",
            )
        self.assertEqual(threshold_search.call_count, 1)
        self.assertEqual(threshold_search.call_args.args[2], 0.20)
        self.assertEqual(selection["selected"]["selected_minimum_specificity"], 0.20)
        self.assertEqual(
            selection["selection_order"],
            ["validation_F1", "validation_AUPRC", "validation_Specificity"],
        )


if __name__ == "__main__":
    unittest.main()
