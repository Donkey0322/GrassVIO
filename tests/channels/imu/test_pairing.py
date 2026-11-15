"""IMU rows are indexed by both timestamps, and a fresh estimate ignores a stored CSV."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from channels.imu.method.basic import Basic
from channels.imu.types import ImuReading
from extract.timestamps import imu_rows_by_interval, load_stamp_table
from scripts.analysis.imu.estimate import estimate_pairs


class MotionPairingTests(unittest.TestCase):
    def test_imu_rows_follow_both_rgb_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write_rgb(root, (1_000, 2_000))
            _write_imu_motion(
                root,
                t0_ns=1_000,
                t1_ns=9_000,
                gyro_samples=0,
                accel_samples=0,
                translation=50.0,
            )
            indexed = imu_rows_by_interval(load_stamp_table(root / "imu_motion.csv"))
            self.assertNotIn((1_000, 2_000), indexed)
            _write_imu_motion(
                root,
                t0_ns=1_000,
                t1_ns=2_000,
                gyro_samples=0,
                accel_samples=0,
                translation=50.0,
            )
            indexed = imu_rows_by_interval(load_stamp_table(root / "imu_motion.csv"))
            row = indexed[(1_000, 2_000)]
            self.assertEqual(int(row["gyro_samples"]), 0)
            self.assertEqual(int(row["accel_samples"]), 0)

    def test_fresh_imu_does_not_read_the_stored_csv(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write_rgb(root, (0, 1_000_000_000))
            _write_static_imu(root)
            _write_imu_motion(
                root,
                t0_ns=0,
                t1_ns=1_000_000_000,
                gyro_samples=4,
                accel_samples=4,
                translation=50.0,
            )
            estimates = estimate_pairs(root, "basic")
            translation = estimates[0][1]["t10"][0]
            self.assertNotEqual(float(translation), 50.0)
            self.assertLess(abs(float(translation)), 1e-3)
            gyro, accel = _static_readings()
            direct = Basic().estimate(gyro, accel, 0, 1_000_000_000)
            rotation = estimates[0][1]["r10"]
            self.assertAlmostEqual(float(rotation[0][0]), direct["r10"][0][0], places=9)


def _write_rgb(root: Path, stamps: tuple[int, ...]) -> None:
    with (root / "rgb_timestamps.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("filename", "global_timestamp_ns"))
        writer.writeheader()
        for index, stamp in enumerate(stamps):
            writer.writerow({"filename": f"{index:06d}.png", "global_timestamp_ns": stamp})


def _write_imu_motion(
    root: Path,
    t0_ns: int,
    t1_ns: int,
    gyro_samples: int,
    accel_samples: int,
    translation: float,
) -> None:
    fields = [
        "pair_index",
        "t0_ns",
        "t1_ns",
        "gyro_samples",
        "accel_samples",
        "t10_x",
        "t10_y",
        "t10_z",
    ]
    fields.extend(f"r10_{row}{col}" for row in range(3) for col in range(3))
    row = {name: "0" for name in fields}
    row.update(
        {
            "pair_index": "0",
            "t0_ns": str(t0_ns),
            "t1_ns": str(t1_ns),
            "gyro_samples": str(gyro_samples),
            "accel_samples": str(accel_samples),
            "t10_x": str(translation),
            "r10_00": "1",
            "r10_11": "1",
            "r10_22": "1",
        }
    )
    with (root / "imu_motion.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


def _static_readings() -> tuple[list[ImuReading], list[ImuReading]]:
    gyro: list[ImuReading] = []
    accel: list[ImuReading] = []
    for index in range(4):
        stamp = 100_000_000 + index * 200_000_000
        gyro.append(
            {
                "timestamp_ns": stamp,
                "angular_velocity": (0.0, 0.0, 0.0),
                "linear_acceleration": (0.0, 0.0, 0.0),
            }
        )
        accel.append(
            {
                "timestamp_ns": stamp,
                "angular_velocity": (0.0, 0.0, 0.0),
                "linear_acceleration": (0.0, 0.0, 9.80665),
            }
        )
    return gyro, accel


def _write_static_imu(root: Path) -> None:
    gyro, accel = _static_readings()
    with (root / "gyro.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "global_timestamp_ns",
                "angular_velocity_x",
                "angular_velocity_y",
                "angular_velocity_z",
            ),
        )
        writer.writeheader()
        for reading in gyro:
            writer.writerow(
                {
                    "global_timestamp_ns": reading["timestamp_ns"],
                    "angular_velocity_x": 0,
                    "angular_velocity_y": 0,
                    "angular_velocity_z": 0,
                }
            )
    with (root / "accel.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "global_timestamp_ns",
                "linear_acceleration_x",
                "linear_acceleration_y",
                "linear_acceleration_z",
            ),
        )
        writer.writeheader()
        for reading in accel:
            writer.writerow(
                {
                    "global_timestamp_ns": reading["timestamp_ns"],
                    "linear_acceleration_x": 0,
                    "linear_acceleration_y": 0,
                    "linear_acceleration_z": 9.80665,
                }
            )


if __name__ == "__main__":
    unittest.main()
