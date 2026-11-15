# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# Call sites pass plain fixture rows or tuples where the signature names a narrower record.
# pyright: reportArgumentType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false
"""The command-line pipeline assembles extracted CSVs into motion rows."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.analysis.imu.estimate import estimate_pairs, write_csv

STATIC_FORCE = (0.0, 0.0, 9.80665)
ACCEL_FORCE = (1.0, 0.0, 9.80665)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class MainTest(unittest.TestCase):
    def test_estimate_pairs_writes_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = [
                {
                    "index": i,
                    "filename": f"{i:06d}.png",
                    "timestamp_ns": t,
                    "header_stamp_ns": t,
                    "global_timestamp": "",
                    "global_timestamp_ns": t,
                    "system_time": "",
                    "frame_number": "",
                    "metadata": "",
                }
                for i, t in enumerate((1_000_000_000, 2_000_000_000, 3_000_000_000))
            ]
            _write_csv(
                root / "rgb_timestamps.csv",
                [
                    "index",
                    "filename",
                    "timestamp_ns",
                    "header_stamp_ns",
                    "global_timestamp",
                    "global_timestamp_ns",
                    "system_time",
                    "frame_number",
                    "metadata",
                ],
                frames,
            )

            imu_fields = [
                "timestamp_ns",
                "header_stamp_ns",
                "global_timestamp",
                "global_timestamp_ns",
                "system_time",
                "frame_number",
                "metadata",
            ]
            gyro_rows = []
            accel_rows = []
            for stamp in range(500_000_000, 1_000_000_000, 10_000_000):
                base = {
                    "timestamp_ns": stamp,
                    "header_stamp_ns": stamp,
                    "global_timestamp": "",
                    "global_timestamp_ns": stamp,
                    "system_time": "",
                    "frame_number": "",
                    "metadata": "",
                }
                accel_rows.append(
                    {
                        **base,
                        "linear_acceleration_x": STATIC_FORCE[0],
                        "linear_acceleration_y": STATIC_FORCE[1],
                        "linear_acceleration_z": STATIC_FORCE[2],
                    }
                )
            for stamp in range(1_000_000_000, 3_000_000_001, 10_000_000):
                base = {
                    "timestamp_ns": stamp,
                    "header_stamp_ns": stamp,
                    "global_timestamp": "",
                    "global_timestamp_ns": stamp,
                    "system_time": "",
                    "frame_number": "",
                    "metadata": "",
                }
                accel_rows.append(
                    {
                        **base,
                        "linear_acceleration_x": ACCEL_FORCE[0],
                        "linear_acceleration_y": ACCEL_FORCE[1],
                        "linear_acceleration_z": ACCEL_FORCE[2],
                    }
                )
                gyro_rows.append(
                    {
                        **base,
                        "angular_velocity_x": 0.0,
                        "angular_velocity_y": 0.0,
                        "angular_velocity_z": 0.0,
                    }
                )
            _write_csv(
                root / "accel.csv",
                imu_fields
                + ["linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z"],
                accel_rows,
            )
            _write_csv(
                root / "gyro.csv",
                imu_fields + ["angular_velocity_x", "angular_velocity_y", "angular_velocity_z"],
                gyro_rows,
            )

            estimates = estimate_pairs(root, "basic")
            self.assertEqual(len(estimates), 2)
            out = root / "imu_motion.csv"
            write_csv(out, estimates)
            with out.open(newline="") as handle:
                written = list(csv.DictReader(handle))
            self.assertEqual(len(written), 2)
            self.assertEqual(written[0]["pair_index"], "0")
            self.assertEqual(written[0]["t0_ns"], "1000000000")
            self.assertEqual(written[0]["t1_ns"], "2000000000")
            self.assertIn("r10_00", written[0])
            self.assertIn("t10_x", written[0])


if __name__ == "__main__":
    unittest.main()
