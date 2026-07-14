import unittest

import numpy as np

from osfa_ppg.protocol import FrozenExternalProtocol, ProtocolViolation


class ProtocolTests(unittest.TestCase):
    def test_mcmed_cannot_be_used_for_fitting(self):
        with self.assertRaises(ProtocolViolation):
            FrozenExternalProtocol().assert_fit_dataset("MC-MED")

    def test_external_archive_rejects_development_arrays(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad_external.npz"
            np.savez(
                path,
                x_test=np.zeros((2, 500, 17), dtype=np.float32),
                y_test=np.array([0, 1]),
                x_val=np.zeros((2, 500, 17), dtype=np.float32),
                y_val=np.array([0, 1]),
            )
            with self.assertRaises(ProtocolViolation):
                FrozenExternalProtocol().validate_external_npz(path)

    def test_external_archive_accepts_test_only(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "external.npz"
            np.savez(
                path,
                x_test=np.zeros((2, 500, 17), dtype=np.float32),
                y_test=np.array([0, 1]),
            )
            FrozenExternalProtocol().validate_external_npz(path)


if __name__ == "__main__":
    unittest.main()
