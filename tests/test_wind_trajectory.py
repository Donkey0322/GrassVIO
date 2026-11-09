"""Moving-camera wind clips keep a rotation comparison when velocity is unknown."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from features.wind_trajectory import (
    CLIPS,
    check_clip,
    imu_position_series,
    read_segments,
    reference_policy,
    run,
)
from simulate.camera import COLOR


def _scene() -> np.ndarray:
    image = np.full((COLOR.height, COLOR.width), 20, dtype=np.uint8)
    rng = np.random.default_rng(1)
    for _ in range(80):
        x = int(rng.integers(40, 600))
        y = int(rng.integers(40, 440))
        cv2.circle(image, (x, y), int(rng.integers(6, 12)), int(rng.integers(80, 255)), -1)
    return image


def _write_recording(folder: Path, stamps: list[int], images: list[np.ndarray]) -> None:
    rgb = folder / "rgb"
    depth = folder / "depth"
    rgb.mkdir()
    depth.mkdir()
    color_rows: list[dict[str, object]] = []
    depth_rows: list[dict[str, object]] = []
    for index, (stamp, image) in enumerate(zip(stamps, images, strict=True)):
        name = f"{index:06d}.png"
        cv2.imwrite(str(rgb / name), image)
        cv2.imwrite(str(depth / name), np.full(image.shape, 1000, dtype=np.uint16))
        color_rows.append({"index": index, "filename": name, "global_timestamp_ns": stamp})
        depth_rows.append({"index": index, "filename": name, "global_timestamp_ns": stamp})
    _table(folder / "rgb_timestamps.csv", color_rows)
    _table(folder / "depth_timestamps.csv", depth_rows)
    (folder / "metadata.json").write_text(
        json.dumps({"streams": {"depth": {"depth_units": "0.001"}}}),
        encoding="utf-8",
    )


def _table(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "filename", "global_timestamp_ns"])
        writer.writeheader()
        writer.writerows(rows)


def _imu(
    folder: Path, samples: list[tuple[int, tuple[float, float, float], tuple[float, float, float]]]
) -> None:
    gyro = ["global_timestamp_ns,angular_velocity_x,angular_velocity_y,angular_velocity_z"]
    accel = [
        "global_timestamp_ns,linear_acceleration_x,linear_acceleration_y,linear_acceleration_z"
    ]
    for stamp, rate, force in samples:
        gyro.append(f"{stamp},{rate[0]},{rate[1]},{rate[2]}")
        accel.append(f"{stamp},{force[0]},{force[1]},{force[2]}")
    (folder / "gyro.csv").write_text("\n".join(gyro) + "\n", encoding="utf-8")
    (folder / "accel.csv").write_text("\n".join(accel) + "\n", encoding="utf-8")


def _samples(
    start: int, stop: int, step: int
) -> list[tuple[int, tuple[float, float, float], tuple[float, float, float]]]:
    rows: list[tuple[int, tuple[float, float, float], tuple[float, float, float]]] = []
    for stamp in range(start, stop + 1, step):
        force = (1.0, 0.0, 9.81) if stamp >= 1_000_000_000 else (0.0, 0.0, 9.81)
        rows.append((stamp, (0.0, 0.0, 0.0), force))
    return rows


class MovingStartTests(unittest.TestCase):
    def test_reviewed_clips_have_no_rest_velocity(self) -> None:
        labels = Path(__file__).resolve().parents[1] / "data" / "recording_labels" / "segments.csv"
        rows = read_segments(labels)
        for clip in CLIPS:
            check_clip(rows, clip)
            policy = reference_policy(rows, clip.recording, clip.start_frame)
            self.assertFalse(policy.calibrated)
            self.assertFalse(policy.translation)
            self.assertIn("unavailable", policy.translation_reason)
            self.assertIn("Uncalibrated", policy.gyro_reason)
        walking = reference_policy(rows, "20261106_085301", 185)
        self.assertIn("zero velocity", walking.translation_reason)
        self.assertIn("0-57", walking.translation_reason)

    def test_a_reviewed_stationary_interval_is_a_velocity_source(self) -> None:
        from features.wind_trajectory import SegmentRow

        rows = [
            SegmentRow(
                "rec", 0, 10, "stationary", "tripod_still", "no_visible_wind", "stable", "reviewed"
            ),
            SegmentRow(
                "rec", 11, 40, "moving", "handheld_walk", "visible_wind", "stable", "reviewed"
            ),
        ]
        policy = reference_policy(rows, "rec", 11)
        self.assertTrue(policy.calibrated)
        self.assertTrue(policy.translation)
        self.assertEqual((policy.stationary_start, policy.stationary_end), (0, 10))
        self.assertNotIn("unavailable", policy.translation_reason)

    def test_moving_start_reports_rotation_and_unavailable_translation(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene = _scene()
            _write_recording(root, [0, 33_000_000], [scene, scene])
            _imu(root, _samples(-20_000_000, 50_000_000, 5_000_000))
            run(root, root / "out", 0, 1, seed=11)
            with (root / "out" / "summary.csv").open(newline="") as handle:
                summary = list(csv.DictReader(handle))
            with (root / "out" / "steps.csv").open(newline="") as handle:
                steps = list(csv.DictReader(handle))
            with (root / "out" / "trajectory.csv").open(newline="") as handle:
                trajectory = list(csv.DictReader(handle))
            notes = (root / "out" / "notes.txt").read_text(encoding="utf-8")
        self.assertEqual([row["mode"] for row in summary], ["off", "residual", "spatial", "random"])
        for row in summary:
            self.assertEqual(row["translation_reference"], "unavailable")
            self.assertEqual(row["gyro_reference"], "uncalibrated")
            self.assertEqual(row["median_step_difference_m"], "unavailable")
            self.assertEqual(row["final_position_difference_m"], "unavailable")
            self.assertEqual(row["imu_final_distance_from_start_m"], "unavailable")
            angle = float(row["median_step_rotation_difference_deg"])
            self.assertLess(angle, 1.0)
            self.assertEqual(row["random_seed"], "11")
            self.assertEqual(row["comparison_coverage"], "1/1")
        for row in steps:
            self.assertEqual(row["imu_position_difference_m"], "unavailable")
            self.assertNotEqual(row["imu_rotation_difference_deg"], "")
            self.assertNotEqual(row["imu_rotation_difference_deg"], "unavailable")
        imu_rows = [row for row in trajectory if row["mode"] == "imu"]
        self.assertTrue(all(row["x_m"] == "unavailable" for row in imu_rows))
        visual = [row for row in trajectory if row["mode"] == "off"]
        self.assertTrue(all(row["x_m"] != "unavailable" for row in visual))
        self.assertIn("Uncalibrated", notes)
        self.assertIn("unavailable", notes)
        self.assertIn("basic", notes)

    def test_stationary_start_still_reports_translation(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene = _scene()
            _write_recording(root, [0, 1_000_000_000, 1_033_000_000], [scene, scene, scene])
            _imu(root, _samples(-20_000_000, 1_050_000_000, 10_000_000))
            run(root, root / "out", 1, 2, 0, 0, seed=11)
            with (root / "out" / "summary.csv").open(newline="") as handle:
                summary = list(csv.DictReader(handle))
        self.assertEqual(summary[0]["translation_reference"], "available")
        self.assertEqual(summary[0]["gyro_reference"], "bias_corrected")
        float(summary[0]["median_step_difference_m"])
        float(summary[0]["median_step_rotation_difference_deg"])

    def test_unavailable_translation_is_not_a_position_line(self) -> None:
        self.assertIsNone(
            imu_position_series(
                [{"frame": "0", "x_m": "unavailable", "y_m": "unavailable", "z_m": "unavailable"}]
            )
        )
        series = imu_position_series(
            [
                {"frame": "0", "x_m": "0", "y_m": "0", "z_m": "0"},
                {"frame": "1", "x_m": "0.1", "y_m": "0", "z_m": "0.2"},
            ]
        )
        assert series is not None
        self.assertEqual(series.name, "IMU reference")
        self.assertEqual(series.positions.shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
