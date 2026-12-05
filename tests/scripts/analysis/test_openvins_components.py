"""World component tables keep the common anchor and declare their axes."""

# SciPy rotation stubs leave matrix results partially unknown.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.analysis.openvins.export_component_csvs import (
    RECORDED_FORMAT,
    RecordingSeries,
    anchor_relative_displacement,
    map_world_vectors,
    relative_world_rotation_deg,
    validate_outputs,
    write_recording_csvs,
)


def _series() -> RecordingSeries:
    yaw = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    rotations = np.stack(
        [
            np.eye(3),
            Rotation.from_euler("x", 90, degrees=True).as_matrix(),
            Rotation.from_euler("x", 90, degrees=True).as_matrix(),
        ]
    )
    translation = anchor_relative_displacement(centers, 0, yaw)
    rotation = relative_world_rotation_deg(rotations, 0, yaw)
    openvins = np.array([[0.0, 0.0, 0.0], [np.nan, np.nan, np.nan], [0.0, 1.0, 0.0]])
    return RecordingSeries(
        recording="20261119_fixture",
        frames=np.array([2, 3, 4]),
        timestamps_ns=np.array([10, 20, 30]),
        times_s=np.array([0.0, 0.01, 0.02]),
        raw_translation_m=translation,
        raw_rotation_deg=rotation,
        openvins_translation_m=map_world_vectors(openvins, np.eye(3)),
        grassvio_rotation_deg=rotation,
        anchor_frame=2,
        anchor_timestamp_ns=10,
        openvins_points=2,
        alignment_rmse_m=0.0,
        anchor_poses={
            "visual": {
                "center_m": [0.0, 0.0, 0.0],
                "rotation_row_major": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            }
        },
        world_metadata={
            "format": RECORDED_FORMAT,
            "recording": "20261119_fixture",
            "reference": {"frame": 2, "timestamp_ns": 10},
            "rotation_world_from_camera": np.eye(3).tolist(),
            "translation_world_from_camera_m": [0.0, 0.0, 0.1],
        },
    )


class ComponentWorldTests(unittest.TestCase):
    def test_yaw_maps_chain_axes_into_world(self) -> None:
        yaw = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [np.nan, np.nan, np.nan]])
        displacement = anchor_relative_displacement(centers, 0, yaw)
        np.testing.assert_allclose(displacement[0], 0.0, atol=1e-12)
        np.testing.assert_allclose(displacement[1], [0.0, 1.0, 0.0], atol=1e-12)
        self.assertTrue(np.isnan(displacement[2]).all())
        rotations = np.stack(
            [np.eye(3), Rotation.from_euler("x", 90, degrees=True).as_matrix()]
        )
        rotated = relative_world_rotation_deg(rotations, 0, yaw)
        np.testing.assert_allclose(rotated[0], 0.0, atol=1e-8)
        np.testing.assert_allclose(rotated[1], [0.0, 90.0, 0.0], atol=1e-6)

    def test_writer_declares_world_and_keeps_anchor_gaps(self) -> None:
        series = _series()
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / series.recording
            dataset.mkdir()
            written = write_recording_csvs(dataset, series)
            validate_outputs(dataset, series)
            with (dataset / "openvins_compensated_translation_x.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = list(csv.DictReader(handle))
            sidecar = json.loads((dataset / "component_world_frame.json").read_text())
            anchor = json.loads((dataset / "component_anchor.json").read_text())
        self.assertEqual(len(written), 14)
        self.assertEqual(rows[0]["coordinate_frame"], RECORDED_FORMAT)
        self.assertEqual(rows[0]["common_anchor_frame"], "2")
        self.assertEqual(rows[1]["openvins_compensated_translation_x_m"], "nan")
        self.assertEqual(sidecar["format"], RECORDED_FORMAT)
        self.assertEqual(anchor["timestamp_ns"], 10)
        self.assertEqual(anchor["pose_basis"][:5], "chain")


if __name__ == "__main__":
    unittest.main()
