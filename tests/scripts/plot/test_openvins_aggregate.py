"""The aggregate entry forwards the OpenVINS root into the world reader."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.plot.openvins_aggregate import load_errors


class AggregateSignatureTest(unittest.TestCase):
    def test_load_errors_accepts_the_openvins_root(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / "20261119_missing"
            dataset.mkdir()
            with self.assertRaises((FileNotFoundError, ValueError)):
                load_errors(dataset, 5_000_000, root / "openvins")


if __name__ == "__main__":
    unittest.main()
