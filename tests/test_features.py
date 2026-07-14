import unittest

import numpy as np
import pandas as pd

from osfa_ppg.features import FULL17_FEATURES, TensorPreprocessor, derive_full17, interpolate_full17


def synthetic_beats(n=12):
    index = np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "T_pi": 0.8 + index * 0.002,
            "T_sp": 0.25 + index * 0.001,
            "A_on": 0.1 + index * 0.001,
            "A_sp": 1.0 + index * 0.01,
            "A_off": 0.2 + index * 0.001,
            "T_u": 0.08 + index * 0.0002,
            "T_v": 0.35 + index * 0.0002,
            "T_a": 0.05 + index * 0.0001,
            "T_b": 0.12 + index * 0.0001,
            "T_c": 0.20 + index * 0.0001,
        }
    )


class FeatureTests(unittest.TestCase):
    def test_all_relative_channels_use_centered_baseline_formula(self):
        beats = synthetic_beats()
        features = derive_full17(beats, baseline_beats=10, relative_epsilon=1e-12)
        pulse_amplitude = beats["A_sp"] - np.minimum(beats["A_on"], beats["A_off"])
        t_dia = beats["T_pi"] - beats["T_sp"]
        sources = {
            "T_sp_Rel": beats["T_sp"],
            "A_sp_Rel": beats["A_sp"],
            "SI_Rel": pulse_amplitude / beats["T_sp"],
            "DSI_Rel": (beats["A_sp"] - beats["A_off"]) / t_dia,
            "T_c_Rel": beats["T_c"],
            "A_off_Rel": beats["A_off"],
            "A_on_Rel": beats["A_on"],
        }
        for name, values in sources.items():
            baseline = values.iloc[:10].median()
            expected = (values - baseline) / (abs(baseline) + 1e-12)
            np.testing.assert_allclose(features[name], expected, rtol=1e-10, atol=1e-12)

    def test_tu_ta_tpi_uses_fiducial_time_difference(self):
        beats = synthetic_beats()
        features = derive_full17(beats)
        expected = (beats["T_u"] - beats["T_a"]) / beats["T_pi"]
        np.testing.assert_allclose(features["Tu_Ta_Tpi"], expected)

    def test_full17_order_and_tensor_shape(self):
        features = derive_full17(synthetic_beats())
        self.assertEqual(tuple(features.columns), FULL17_FEATURES)
        tensor = interpolate_full17(features)
        self.assertEqual(tensor.shape, (500, 17))

    def test_preprocessor_uses_training_statistics(self):
        tensor = interpolate_full17(derive_full17(synthetic_beats()))
        batch = np.stack([tensor, tensor + 1.0]).astype(np.float32)
        preprocessor = TensorPreprocessor.fit(batch)
        transformed = preprocessor.transform(batch)
        self.assertEqual(transformed.shape, (2, 500, 17))
        self.assertTrue(np.isfinite(transformed).all())


if __name__ == "__main__":
    unittest.main()
