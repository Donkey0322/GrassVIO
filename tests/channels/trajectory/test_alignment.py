"""Backend comparison aligns metric camera trajectories without scale."""

from __future__ import annotations

import unittest

import numpy as np

from channels.geometry import rot_z
from channels.trajectory.alignment import apply_alignment, match_by_time, rigid_alignment
from channels.trajectory.types import TrajectoryPoint


def _points(offset_x: float, *, rotation: np.ndarray | None = None) -> list[TrajectoryPoint]:
    rotation = np.eye(3) if rotation is None else rotation
    return [
        TrajectoryPoint(
            timestamp,
            np.array([float(index), offset_x, 0.0]),
            rotation,
            "test",
        )
        for index, timestamp in enumerate((100, 200, 300, 400))
    ]


class AlignmentTests(unittest.TestCase):
    def test_time_pairs_are_one_to_one(self) -> None:
        visual = _points(5.0)
        openvins = _points(0.0)
        pairs = match_by_time(visual, openvins, max_gap_ns=10)
        self.assertEqual(len(pairs), 4)
        self.assertEqual(len({id(pair.openvins) for pair in pairs}), 4)

    def test_rigid_transform_moves_openvins_into_visual_frame(self) -> None:
        openvins = _points(0.0)
        true_rotation = rot_z(25.0)
        translation = np.array([2.0, -3.0, 1.0])
        visual = [
            TrajectoryPoint(
                point.timestamp_ns,
                true_rotation @ point.position_m + translation,
                true_rotation @ point.rotation_world_from_body,
                "visual",
            )
            for point in openvins
        ]
        pairs = match_by_time(visual, openvins, max_gap_ns=0)
        transform = rigid_alignment(pairs)
        aligned = apply_alignment(openvins, transform)
        self.assertLess(transform.position_rmse_m, 1e-10)
        for expected, actual in zip(visual, aligned, strict=True):
            np.testing.assert_allclose(actual.position_m, expected.position_m, atol=1e-10)
            np.testing.assert_allclose(
                actual.rotation_world_from_body,
                expected.rotation_world_from_body,
                atol=1e-10,
            )


if __name__ == "__main__":
    unittest.main()
