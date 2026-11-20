"""OpenVINS recorder maps relative ROS stamps onto the RealSense clock."""

from __future__ import annotations

import unittest

from scripts.analysis.openvins.record import absolute_timestamp


class RecordTimestampTests(unittest.TestCase):
    def test_relative_stamp_gets_the_export_origin(self) -> None:
        self.assertEqual(
            absolute_timestamp(2, 3, time_origin_ns=1_000, use_global=False),
            2_000_001_003,
        )

    def test_global_stamp_is_unchanged(self) -> None:
        self.assertEqual(
            absolute_timestamp(2, 3, time_origin_ns=1_000, use_global=True),
            2_000_000_003,
        )


if __name__ == "__main__":
    unittest.main()
