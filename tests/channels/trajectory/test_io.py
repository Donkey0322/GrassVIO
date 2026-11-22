"""Visual, visual/OpenVINS trajectory data keeps one body-to-world convention."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from channels.geometry import rot_z
from channels.trajectory.io import (
    quaternion_xyzw,
    read_trajectory,
    rotation_from_quaternion_xyzw,
    write_trajectory,
)
from channels.trajectory.types import TrajectoryPoint
from channels.trajectory.visual import load_visual_trajectory


class TrajectoryIoTests(unittest.TestCase):
    def test_common_table_round_trips_pose(self) -> None:
        rotation = rot_z(35.0)
        points = [
            TrajectoryPoint(
                100,
                np.array([1.0, 2.0, 3.0]),
                rotation,
                "test",
                frame=4,
            )
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trajectory.csv"
            write_trajectory(path, points)
            loaded = read_trajectory(path)
        np.testing.assert_allclose(loaded[0].position_m, points[0].position_m)
        np.testing.assert_allclose(loaded[0].rotation_world_from_body, rotation)
        self.assertEqual(loaded[0].frame, 4)

    def test_quaternion_order_is_ros_xyzw(self) -> None:
        rotation = rot_z(90.0)
        quaternion = quaternion_xyzw(rotation)
        np.testing.assert_allclose(quaternion, [0.0, 0.0, 2**-0.5, 2**-0.5])
        np.testing.assert_allclose(
            rotation_from_quaternion_xyzw([float(value) for value in quaternion]),
            rotation,
            atol=1e-12,
        )

    def test_visual_table_is_inverted_to_world_from_camera(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trajectory.csv"
            path.write_text(
                "frame,timestamp_ns,x_m,y_m,z_m,source_frame,"
                "r00,r01,r02,r10,r11,r12,r20,r21,r22\n"
                "1,100,1,2,3,0,1,0,0,0,1,0,0,0,1\n",
                encoding="utf-8",
            )
            points = load_visual_trajectory(path)
        self.assertEqual(points[0].source, "visual_rgbd")
        np.testing.assert_allclose(points[0].position_m, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(points[0].rotation_world_from_body, np.eye(3))


if __name__ == "__main__":
    unittest.main()
