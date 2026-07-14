import unittest

import torch

from osfa_ppg.models import resnet1d18


class ModelTests(unittest.TestCase):
    def test_model_tensor_contract(self):
        model = resnet1d18(dropout=0.1)
        x = torch.zeros(2, 500, 17)
        y = model(x)
        self.assertEqual(tuple(y.shape), (2, 1))

    def test_submitted_stage_width_is_fixed(self):
        with self.assertRaisesRegex(ValueError, "base_channels=64"):
            resnet1d18(base_channels=32)


if __name__ == "__main__":
    unittest.main()
