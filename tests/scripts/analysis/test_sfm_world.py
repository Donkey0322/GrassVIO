"""World export of a synthetic metric reconstruction. These poses are not a recording."""

# NumPy stubs leave some linear-algebra members partially unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.analysis.sfm.reconstruct import publish
from scripts.analysis.sfm.world_export import alignment_transform

RECORDING = "clip_a"
ANCHOR = 4
STAMPS = {0: 1000, 4: 4000, 7: 7000}


def _rot_z(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _pose(rotation: np.ndarray, center: np.ndarray) -> list[list[float]]:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = center
    return matrix.tolist()


def _dataset(root: Path) -> Path:
    dataset = root / RECORDING
    dataset.mkdir()
    with (dataset / "rgb_timestamps.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "filename", "global_timestamp_ns"])
        for index, stamp in STAMPS.items():
            writer.writerow([index, f"{index:06d}.png", stamp])
    return dataset


def _sidecar(rotation: np.ndarray, center: np.ndarray) -> dict[str, object]:
    return {
        "format": "grassvio-world-frame-v1",
        "recording": RECORDING,
        "position_unit": "m",
        "reference": {"frame": ANCHOR, "timestamp_ns": STAMPS[ANCHOR]},
        "rotation_world_from_camera": rotation.tolist(),
        "translation_world_from_camera_m": center.tolist(),
    }


def _reconstruction(frames: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict[str, object]:
    ordered = sorted(frames)
    return {
        "recording": RECORDING,
        "synthetic_fixture": True,
        "registered_frames": ordered,
        "timestamps_ns": [STAMPS[frame] for frame in ordered],
        "poses_camera_to_world": [_pose(*frames[frame]) for frame in ordered],
        "pose_units": "metres_from_initial_depth",
        "metric_scale": {
            "status": "estimated",
            "points": 40,
            "scale_m_per_unit": 1.0,
            "relative_median_absolute_deviation": 0.02,
            "source": "first_frame_registered_depth_only",
            "usable": True,
        },
        "depth_used_in_pose_or_bundle_fit": False,
        "imu_used_in_reconstruction": False,
        "diagnostics": {},
        "selected_frames": ordered,
        "unregistered_frames": [],
        "sampling": "ordinary_stride",
    }


class SfmWorldExportTests(unittest.TestCase):
    def test_cloud_and_cameras_share_one_rigid_transform(self) -> None:
        world_rotation = _rot_z(20.0)
        world_center = np.array([0.0, 0.0, 0.5])
        source = {
            0: (np.eye(3), np.zeros(3)),
            4: (_rot_z(12.0), np.array([0.3, -0.1, 0.2])),
            7: (_rot_z(-5.0), np.array([0.8, 0.2, 0.1])),
        }
        points = np.array([[0.0, 0.0, 0.0], [0.25, -0.1, 0.05]])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = _dataset(root)
            sidecar = root / "world_frame.json"
            sidecar.write_text(json.dumps(_sidecar(world_rotation, world_center)))
            output = root / "published"
            internal = output / "internal"
            internal.mkdir(parents=True)
            payload = _reconstruction(source)
            (internal / "reconstruction.json").write_text(json.dumps(payload))
            status = publish(dataset, output, payload, points, sidecar, None, ANCHOR)
            self.assertEqual(status["world_export"], "written")
            self.assertEqual(status["comparison"], "skipped")
            transform = alignment_transform(output / "world" / "world_frame.json")
            mapped = transform.apply(points)
            cloud = _ply_vertices(output / "world" / "structure_world.ply")
            np.testing.assert_allclose(cloud, mapped, atol=1e-6)
            with (output / "world" / "sfm_world.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            anchor = next(row for row in rows if int(row["frame"]) == ANCHOR)
            np.testing.assert_allclose(
                [float(anchor[name]) for name in ("world_x_m", "world_y_m", "world_z_m")],
                world_center,
                atol=1e-8,
            )
            self.assertAlmostEqual(
                float(np.linalg.norm(mapped[1] - mapped[0])), float(np.linalg.norm(points[1]))
            )

    def test_missing_anchor_or_scale_keeps_the_raw_reconstruction(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = _dataset(root)
            sidecar = root / "world_frame.json"
            sidecar.write_text(json.dumps(_sidecar(np.eye(3), np.array([0.0, 0.0, 0.4]))))
            output = root / "published"
            (output / "internal").mkdir(parents=True)
            payload = _reconstruction({0: (np.eye(3), np.zeros(3))})
            (output / "internal" / "reconstruction.json").write_text(json.dumps(payload))
            status = publish(dataset, output, payload, np.zeros((1, 3)), sidecar, None, ANCHOR)
            self.assertEqual(status["world_export"], "blocked")
            self.assertIn("f4", str(status["world_export_reason"]))
            self.assertFalse((output / "world" / "sfm_world.csv").exists())
            scale = payload["metric_scale"]
            assert isinstance(scale, dict)
            scale["usable"] = False
            payload["pose_units"] = "arbitrary_visual_units"
            payload["registered_frames"] = [0, 4, 7]
            blocked = publish(dataset, output, payload, np.zeros((1, 3)), sidecar, None, ANCHOR)
            self.assertEqual(blocked["world_export"], "blocked")
            self.assertIn("raw reconstruction", str(blocked["world_export_reason"]))
            self.assertTrue((output / "internal" / "reconstruction.json").is_file())


def _ply_vertices(path: Path) -> np.ndarray:
    lines = path.read_text().splitlines()
    start = lines.index("end_header") + 1
    return np.array(
        [[float(value) for value in line.split()] for line in lines[start:]], dtype=float
    )
