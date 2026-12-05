"""Tests for exporting the GrassVIO gravity unit vector."""

# NumPy reductions have partial type information.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.calibration import IMU_TO_COLOR
from channels.imu.alignment.fit import GRAVITY_MAGNITUDE
from scripts.analysis.openvins.export_gravity_unit_vector import (
    OUTPUT_FILENAME,
    extract_recording,
    gravity_in_color_anchor,
    main,
    read_alignment_gravity,
    read_component_anchor,
)


def _write_alignment(path: Path) -> None:
    path.write_text(
        "gravity_imu_m_s2: 0, 0, 9.80665\n"
        "gyro_bias_rad_s: 0, 0, 0\n",
        encoding="utf-8",
    )


def _write_recording(dataset: Path) -> None:
    dataset.mkdir()
    (dataset / "rgb_timestamps.csv").write_text(
        "index,filename,global_timestamp_ns\n"
        "0,000000.png,1000000000\n"
        "1,000001.png,1500000000\n"
        "2,000002.png,1990000000\n",
        encoding="utf-8",
    )
    imu_rows = [
        f"{timestamp},0,0,0\n"
        for timestamp in range(1_000_000_000, 2_000_000_000, 10_000_000)
    ]
    (dataset / "gyro.csv").write_text(
        "global_timestamp_ns,angular_velocity_x,angular_velocity_y,angular_velocity_z\n"
        + "".join(imu_rows),
        encoding="utf-8",
    )
    accel_rows = [
        f"{timestamp},{0.05 + (0.02 if index % 2 else -0.02)},-0.1,-9.8\n"
        for index, timestamp in enumerate(
            range(1_000_000_000, 2_000_000_000, 10_000_000)
        )
    ]
    (dataset / "accel.csv").write_text(
        "global_timestamp_ns,linear_acceleration_x,linear_acceleration_y,"
        "linear_acceleration_z\n"
        + "".join(accel_rows),
        encoding="utf-8",
    )
    with (dataset / "imu_raw_translation_x.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "frame",
                "timestamp_ns",
                "t_s",
                "common_anchor_frame",
                "common_anchor_timestamp_ns",
                "imu_raw_translation_x_m",
            )
        )
        writer.writerow((0, 1_000_000_000, 0.0, 2, 1_990_000_000, 0.0))


class AlignmentGravityTest(unittest.TestCase):
    def test_reads_grassvio_vectors_and_checks_norm(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "alignment.txt"
            _write_alignment(path)
            alignment = read_alignment_gravity(path)
        np.testing.assert_allclose(alignment.gravity_imu_m_s2, [0.0, 0.0, GRAVITY_MAGNITUDE])
        np.testing.assert_allclose(alignment.gyro_bias_rad_s, np.zeros(3))

    def test_constant_gyro_keeps_gravity_in_color_frame(self) -> None:
        gravity = np.array([0.0, 0.0, GRAVITY_MAGNITUDE])
        result = gravity_in_color_anchor(
            gravity,
            np.array([0.0, 500_000_000.0, 1_000_000_000.0]),
            np.zeros((3, 3)),
            np.zeros(3),
            0,
            1_000_000_000,
        )
        expected = np.asarray(IMU_TO_COLOR)[:3, :3] @ gravity
        np.testing.assert_allclose(result, expected / np.linalg.norm(expected), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0, places=12)


class ExportTest(unittest.TestCase):
    def test_writes_one_gravity_vector_at_component_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "20261119_test"
            _write_recording(dataset)
            alignment = root / "alignment.txt"
            _write_alignment(alignment)

            value = extract_recording(
                dataset,
                alignment,
                min_rest_s=0.3,
                fallback_min_rest_s=0.1,
            )

        self.assertEqual(value.anchor_frame, 2)
        self.assertEqual(value.anchor_timestamp_ns, 1_990_000_000)
        self.assertGreater(value.rest_sample_count, 1)
        self.assertTrue(value.rest_selection.startswith("at_start"))
        self.assertAlmostEqual(float(np.linalg.norm(value.unit_vector)), 1.0, places=12)
        mean_gravity = -np.array([0.05, -0.1, -9.8])
        expected = np.asarray(IMU_TO_COLOR)[:3, :3] @ mean_gravity
        np.testing.assert_allclose(
            value.unit_vector,
            expected / np.linalg.norm(expected),
            atol=1e-6,
        )

    def test_cli_writes_the_named_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_root = root / "dataset"
            dataset = dataset_root / "20261119_test"
            dataset.parent.mkdir()
            _write_recording(dataset)
            alignment_root = root / "alignment"
            alignment = alignment_root / dataset.name / "alignment.txt"
            alignment.parent.mkdir(parents=True)
            _write_alignment(alignment)

            code = main(
                [
                    "--dataset-root",
                    str(dataset_root),
                    "--alignment-root",
                    str(alignment_root),
                    "--recording",
                    dataset.name,
                ]
            )
            output = dataset / OUTPUT_FILENAME
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(code, 0)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["frame"], "2")
        self.assertEqual(rows[0]["coordinate_frame"], "rgb_camera_at_common_anchor")
        self.assertGreater(int(rows[0]["rest_samples"]), 1)


class AnchorEvidenceTest(unittest.TestCase):
    def test_metadata_anchor_matches_rgb_without_a_component_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary) / "20261119_test"
            _write_recording(dataset)
            (dataset / "imu_raw_translation_x.csv").unlink()
            (dataset / "component_anchor.json").write_text(
                json.dumps(
                    {
                        "format": "grassvio-component-anchor-v1",
                        "recording": dataset.name,
                        "frame": 2,
                        "timestamp_ns": 1_990_000_000,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(read_component_anchor(dataset), (2, 1_990_000_000))

    def test_metadata_rejects_a_different_recording_or_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary) / "20261119_test"
            _write_recording(dataset)
            (dataset / "component_anchor.json").write_text(
                json.dumps(
                    {
                        "format": "grassvio-component-anchor-v1",
                        "recording": "other",
                        "frame": 2,
                        "timestamp_ns": 1_990_000_000,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_component_anchor(dataset)
            (dataset / "component_anchor.json").write_text(
                json.dumps(
                    {
                        "format": "grassvio-component-anchor-v1",
                        "recording": dataset.name,
                        "frame": 2,
                        "timestamp_ns": 1_000_000_000,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_component_anchor(dataset)


if __name__ == "__main__":
    unittest.main()
