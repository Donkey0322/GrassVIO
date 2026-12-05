"""Synthetic checks for the SfM world-frame import. None of these poses are recorded."""

# NumPy stubs expose partially unknown array helpers.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np

from scripts.analysis.sfm.import_trajectory import (
    IMU_LABEL,
    IMU_SOURCE,
    RGBD_LABEL,
    RGBD_SOURCE,
    import_sfm,
    main,
    sfm_label,
)

REPO = Path(__file__).resolve().parents[3]
RECORDED_DATASET = REPO / "out/extract/20261119_073137"
RECORDED_SIDECAR = (
    REPO / "out/analysis/visual_inertial/dual_imu/20261119_073137/world_frame.json"
)
RECORDED_COMPARISON = (
    REPO / "out/analysis/visual_inertial/dual_imu/20261119_073137/world_trajectory.csv"
)
RECORDED_OUT = REPO / "out/analysis/sfm/20261119_073137"
RECORDING = "clip_a"
ANCHOR_FRAME = 4
ANCHOR_STAMP = 4_000
STAMPS = ((0, 1_000), (4, ANCHOR_STAMP), (7, 7_000), (9, 9_000), (11, 11_000))
RECORDED_ANCHOR_STAMP = 1795091497419595703
RECORDED_ANCHOR_CENTER = (0.0, 0.0, 0.45454833222240476)


def rot_z(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def camera_matrix(rotation: np.ndarray, center: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = center
    return pose


def map_pose(
    anchor_rotation: np.ndarray,
    anchor_center: np.ndarray,
    source_rotation: np.ndarray,
    source_center: np.ndarray,
    rotation: np.ndarray,
    center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    align_rotation = anchor_rotation @ source_rotation.T
    align_translation = anchor_center - align_rotation @ source_center
    return align_rotation @ center + align_translation, align_rotation @ rotation


class SfmImportTests(unittest.TestCase):
    def test_rigid_transform_preserves_geometry_and_uses_sidecar_anchor(self) -> None:
        world_rotation = rot_z(25.0)
        world_center = np.array([0.0, 0.0, 0.42])
        source = {
            0: (np.eye(3), np.zeros(3)),
            4: (rot_z(12.0), np.array([0.3, -0.2, 0.1])),
            7: (rot_z(-8.0), np.array([0.7, 0.15, -0.05])),
            9: (rot_z(40.0), np.array([1.1, 0.4, 0.2])),
        }
        expected = {
            frame: map_pose(world_rotation, world_center, *source[ANCHOR_FRAME], *pose)
            for frame, pose in source.items()
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = write_dataset(root, STAMPS)
            sidecar = write_json(
                root / "world_frame.json",
                sidecar_payload(world_rotation, world_center),
            )
            comparison = write_comparison(
                root / "comparison.csv",
                {frame: expected[frame] for frame in (4, 7, 9)},
                world_rotation,
            )
            sfm = write_json(root / "reconstruction.json", reconstruction_payload(source))
            output = root / "published"
            code = main(
                [
                    "--dataset",
                    str(dataset),
                    "--sfm",
                    str(sfm),
                    "--world-frame",
                    str(sidecar),
                    "--comparison",
                    str(comparison),
                    "--out",
                    str(output),
                ]
            )
            self.assertEqual(code, 0)
            summary = json.loads((output / "comparison_summary.json").read_text())
            rows = read_rows(output / "sfm_world.csv")
            common = read_rows(output / "common_samples.csv")
            png_size = (output / f"{RECORDING}_xy_overlay.png").stat().st_size
            component_size = (output / f"{RECORDING}_xyz_components.png").stat().st_size
            sidecar_out = json.loads((output / "world_frame.json").read_text())
            summary_text = (output / "summary.md").read_text()

        self.assertEqual([int(row["frame"]) for row in rows], [0, 4, 7, 9])
        self.assertEqual(rows[0]["timestamp_ns"], "1000")
        self.assertNotIn(0, [int(row["frame"]) for row in common])
        self.assertEqual([row["role"] for row in common], ["alignment", "scored", "scored"])
        anchor = rows[1]
        self.assertTrue(
            np.allclose(
                [float(anchor[f"world_{axis}_m"]) for axis in "xyz"], world_center, atol=1e-8
            )
        )
        self.assertTrue(
            np.allclose(matrix_from_row(anchor), world_rotation, atol=1e-8, rtol=0)
        )
        got = {int(row["frame"]): row for row in rows}
        for frame in (7, 9):
            center, rotation = expected[frame]
            self.assertTrue(
                np.allclose(
                    [float(got[frame][f"world_{axis}_m"]) for axis in "xyz"], center, atol=1e-8
                )
            )
            self.assertTrue(np.allclose(matrix_from_row(got[frame]), rotation, atol=1e-8, rtol=0))
        raw_distance = float(np.linalg.norm(source[7][1] - source[9][1]))
        out_distance = float(
            np.linalg.norm(
                np.array([float(got[7][f"world_{axis}_m"]) for axis in "xyz"])
                - np.array([float(got[9][f"world_{axis}_m"]) for axis in "xyz"])
            )
        )
        self.assertAlmostEqual(out_distance, raw_distance, places=8)
        self.assertFalse(np.isclose(out_distance, raw_distance * 2.5))
        relative = source[7][0].T @ source[9][0]
        converted = matrix_from_row(got[7]).T @ matrix_from_row(got[9])
        self.assertTrue(np.allclose(relative, converted, atol=1e-8, rtol=0))
        pair = f"{sfm_label(True)} / {RGBD_LABEL}"
        self.assertEqual(summary["position_differences_m"][pair]["count"], 2)
        self.assertAlmostEqual(summary["position_differences_m"][pair]["median_m"], 0.04, places=8)
        self.assertAlmostEqual(
            summary["rotation_differences_deg"][pair]["median_deg"], 0.0, places=4
        )
        imu_pair = f"{sfm_label(True)} / {IMU_LABEL}"
        self.assertAlmostEqual(
            summary["rotation_differences_deg"][imu_pair]["median_deg"], 90.0, places=4
        )
        self.assertEqual(summary["alignment_mode"], "rigid")
        self.assertFalse(summary["scale"]["applied_again"])
        self.assertEqual(summary["scale"]["coefficient_m_per_unit"], 2.5)
        self.assertEqual(summary["input"]["upstream_commit"], "synthetic-not-a-recording")
        self.assertIn("RGB-D assisted", summary["coverage_note"])
        self.assertEqual(summary["sfm_sampling"], "sparse")
        self.assertIn("Missing RGB frames are left empty", summary["coverage_note"])
        self.assertGreater(png_size, 1000)
        self.assertGreater(component_size, 1000)
        self.assertEqual(sidecar_out["reference"]["frame"], ANCHOR_FRAME)
        self.assertEqual(sidecar_out["sfm_source"]["synthetic_fixture"], True)
        self.assertTrue(summary_text.startswith("# clip_a"))

    def test_same_grassvio_basis_keeps_coordinates(self) -> None:
        world_rotation = rot_z(25.0)
        world_center = np.array([0.0, 0.0, 0.42])
        source = {
            0: (np.eye(3), np.zeros(3)),
            4: (rot_z(12.0), np.array([0.3, -0.2, 0.1])),
            7: (rot_z(-8.0), np.array([0.7, 0.15, -0.05])),
            9: (rot_z(40.0), np.array([1.1, 0.4, 0.2])),
        }
        world = {
            frame: map_pose(world_rotation, world_center, *source[ANCHOR_FRAME], *pose)
            for frame, pose in source.items()
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = write_dataset(root, STAMPS)
            basis = sidecar_payload(world_rotation, world_center)
            sidecar = write_json(root / "world_frame.json", basis)
            poses: list[Any] = []
            for frame in (0, 4, 7, 9):
                center, rotation = world[frame]
                poses.append(camera_matrix(rotation, center).tolist())
            payload: dict[str, Any] = {
                "recording": f"{RECORDING}.db3",
                "units": "metres",
                "synthetic_fixture": True,
                "registered_frames": [0, 4, 7, 9],
                "sfm_poses_camera_to_world": poses,
                "world_from_first_rgb_camera": poses[0],
                "world_frame_inputs": basis,
                "metric_scale": metric_scale(),
                "upstream_commit": "synthetic-not-a-recording",
            }
            sfm = write_json(root / "world-poses.json", payload)
            loaded = json.loads(sfm.read_text())["sfm_poses_camera_to_world"]
            output = root / "published"
            summary = import_sfm(
                dataset,
                sfm,
                sidecar,
                write_comparison(root / "comparison.csv", world, world_rotation),
                output,
            )
            rows = {int(row["frame"]): row for row in read_rows(output / "sfm_world.csv")}
        self.assertEqual(summary["alignment_mode"], "copy")
        for index, frame in enumerate((0, 4, 7, 9)):
            pose = loaded[index]
            for axis, value in zip("xyz", (pose[0][3], pose[1][3], pose[2][3]), strict=True):
                self.assertEqual(rows[frame][f"world_{axis}_m"], format(float(value), ".17g"))
            for row_index in range(3):
                for column in range(3):
                    field = f"world_from_camera_r{row_index}{column}"
                    text = format(float(pose[row_index][column]), ".17g")
                    self.assertEqual(rows[frame][field], text)

    def test_exported_world_poses_use_one_rigid_transform(self) -> None:
        world_rotation = rot_z(25.0)
        world_center = np.array([0.0, 0.0, 0.42])
        source = {
            0: (np.eye(3), np.zeros(3)),
            4: (rot_z(12.0), np.array([0.3, -0.2, 0.1])),
            7: (rot_z(-8.0), np.array([0.7, 0.15, -0.05])),
            9: (rot_z(40.0), np.array([1.1, 0.4, 0.2])),
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = write_dataset(root, STAMPS)
            sidecar = write_json(
                root / "world_frame.json", sidecar_payload(world_rotation, world_center)
            )
            poses = [camera_matrix(*source[frame]).tolist() for frame in (0, 4, 7, 9)]
            payload = {
                "recording": RECORDING,
                "units": "metres",
                "synthetic_fixture": True,
                "registered_frames": [0, 4, 7, 9],
                "sfm_poses_camera_to_world": poses,
                "world_from_first_rgb_camera": poses[0],
                "world_frame_inputs": {
                    "recording": f"{RECORDING}.db3",
                    "gravity_down_camera0": [0.0, 1.0, 0.0],
                    "mean_feature_depth_m": 1.2,
                },
                "metric_scale": metric_scale(),
            }
            summary = import_sfm(
                dataset,
                write_json(root / "world-poses.json", payload),
                sidecar,
                write_comparison(
                    root / "comparison.csv",
                    {
                        frame: map_pose(
                            world_rotation, world_center, *source[ANCHOR_FRAME], *pose
                        )
                        for frame, pose in source.items()
                    },
                    world_rotation,
                ),
                root / "published",
            )
        self.assertEqual(summary["alignment_mode"], "rigid")
        self.assertAlmostEqual(summary["anchor_camera_center_m"][2], 0.42, places=8)

    def test_rejects_bad_inputs_without_writing_world_output(self) -> None:
        world_rotation = rot_z(25.0)
        world_center = np.array([0.0, 0.0, 0.42])
        source = {
            0: (np.eye(3), np.zeros(3)),
            4: (rot_z(12.0), np.array([0.3, -0.2, 0.1])),
            7: (rot_z(-8.0), np.array([0.7, 0.15, -0.05])),
            9: (rot_z(40.0), np.array([1.1, 0.4, 0.2])),
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = write_dataset(root, STAMPS)
            sidecar = write_json(
                root / "world_frame.json", sidecar_payload(world_rotation, world_center)
            )
            expected = {
                frame: map_pose(world_rotation, world_center, *source[ANCHOR_FRAME], *pose)
                for frame, pose in source.items()
            }
            comparison = write_comparison(root / "comparison.csv", expected, world_rotation)
            output = root / "published"
            output.mkdir()
            (output / "marker.txt").write_text("keep")
            cases: tuple[tuple[str, dict[str, object], str], ...] = (
                (
                    "wrong-recording",
                    {**reconstruction_payload(source), "recording": "clip_b.db3"},
                    "does not match",
                ),
                (
                    "prefixed-recording",
                    {**reconstruction_payload(source), "recording": f"notes-{RECORDING}.db3"},
                    "does not match",
                ),
                (
                    "bad-timestamp",
                    {**reconstruction_payload(source), "timestamps_ns": [1_000, 4_000, 7_000, 1]},
                    "rgb global_timestamp_ns",
                ),
                (
                    "arbitrary-scale",
                    {**reconstruction_payload(source), "pose_units": "arbitrary_visual_units"},
                    "arbitrary scale is blocked",
                ),
                (
                    "unusable-scale",
                    {
                        **reconstruction_payload(source),
                        "metric_scale": {**metric_scale(), "usable": False},
                    },
                    "not marked usable",
                ),
                (
                    "fitted-scale",
                    {
                        **reconstruction_payload(source),
                        "metric_scale": {**metric_scale(), "source": "rgbd_trajectory_fit"},
                    },
                    "RGB-D fitted scale",
                ),
                (
                    "summary",
                    {"recording": f"{RECORDING}.db3", "shared_frame_count": 30, "pairs": {}},
                    "not per-frame poses",
                ),
                (
                    "missing-anchor",
                    reconstruction_payload({frame: source[frame] for frame in (0, 7, 9)}),
                    "not in the SfM poses",
                ),
                (
                    "moved-origin",
                    reconstruction_payload(
                        {0: source[4], 4: source[0], 7: source[7], 9: source[9]}
                    ),
                    "fixed SfM camera",
                ),
                (
                    "unknown-frame",
                    reconstruction_payload(
                        {0: source[0], 3: source[4], 7: source[7], 9: source[9]}
                    ),
                    "not in the RGB timestamp table",
                ),
            )
            for name, payload, message in cases:
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, message):
                        import_sfm(
                            dataset,
                            write_json(root / f"{name}.json", payload),
                            sidecar,
                            comparison,
                            output,
                        )
            wrong_clock = dict(sidecar_payload(world_rotation, world_center))
            wrong_clock["reference"] = {"frame": ANCHOR_FRAME, "timestamp_ns": 123}
            with self.subTest(name="sidecar-timestamp"):
                with self.assertRaisesRegex(ValueError, "does not match rgb global_timestamp_ns"):
                    import_sfm(
                        dataset,
                        write_json(root / "good.json", reconstruction_payload(source)),
                        write_json(root / "wrong-sidecar.json", wrong_clock),
                        comparison,
                        output,
                    )
            drifted = read_rows(comparison)
            drifted[0]["timestamp_ns"] = "999"
            write_rows(root / "drifted.csv", drifted)
            with self.subTest(name="comparison-timestamp"):
                with self.assertRaisesRegex(ValueError, "does not match rgb global_timestamp_ns"):
                    import_sfm(
                        dataset,
                        write_json(root / "good.json", reconstruction_payload(source)),
                        sidecar,
                        root / "drifted.csv",
                        output,
                    )
            with self.subTest(name="output-replaces-input"):
                with self.assertRaisesRegex(ValueError, "would replace"):
                    import_sfm(
                        dataset,
                        write_json(root / "good.json", reconstruction_payload(source)),
                        sidecar,
                        comparison,
                        dataset,
                    )
            claimed = {
                "recording": f"{RECORDING}.db3",
                "units": "metres",
                "synthetic_fixture": True,
                "registered_frames": [0, 4, 7, 9],
                "sfm_poses_camera_to_world": [
                    camera_matrix(*source[frame]).tolist() for frame in (0, 4, 7, 9)
                ],
                "world_from_first_rgb_camera": camera_matrix(*source[0]).tolist(),
                "world_frame_inputs": sidecar_payload(world_rotation, world_center),
                "metric_scale": metric_scale(),
            }
            with self.subTest(name="false-basis-claim"):
                with self.assertRaisesRegex(ValueError, "anchor camera pose differs"):
                    import_sfm(
                        dataset,
                        write_json(root / "claimed.json", claimed),
                        sidecar,
                        comparison,
                        output,
                    )
            claimed["world_from_first_rgb_camera"] = camera_matrix(*source[4]).tolist()
            with self.subTest(name="unverified-direction"):
                with self.assertRaisesRegex(ValueError, "direction is not verified"):
                    import_sfm(
                        dataset,
                        write_json(root / "direction.json", claimed),
                        sidecar,
                        comparison,
                        output,
                    )
            self.assertEqual((output / "marker.txt").read_text(), "keep")
            self.assertFalse((output / "sfm_world.csv").exists())
            self.assertEqual(list(root.glob(".published-*")), [])

    def test_insufficient_overlap_reports_the_reason(self) -> None:
        world_rotation = rot_z(25.0)
        world_center = np.array([0.0, 0.0, 0.42])
        source = {
            0: (np.eye(3), np.zeros(3)),
            4: (rot_z(12.0), np.array([0.3, -0.2, 0.1])),
            7: (rot_z(-8.0), np.array([0.7, 0.15, -0.05])),
        }
        world = {
            frame: map_pose(world_rotation, world_center, *source[ANCHOR_FRAME], *pose)
            for frame, pose in source.items()
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = write_dataset(root, STAMPS)
            rows = comparison_rows({ANCHOR_FRAME: world[ANCHOR_FRAME]}, world_rotation)
            summary = import_sfm(
                dataset,
                write_json(root / "reconstruction.json", reconstruction_payload(source)),
                write_json(
                    root / "world_frame.json", sidecar_payload(world_rotation, world_center)
                ),
                write_rows(root / "comparison.csv", rows),
                root / "published",
            )
            sfm_rows = read_rows(root / "published" / "sfm_world.csv")
        self.assertEqual(summary["scored_sample_count"], 0)
        self.assertIn("alignment frame", summary["difference_reason"])
        self.assertIsNone(summary["position_differences_m"])
        self.assertEqual([int(row["frame"]) for row in sfm_rows], [0, 4, 7])

    def test_recorded_anchor_matches_shared_sidecar(self) -> None:
        if not (
            RECORDED_DATASET.is_dir()
            and RECORDED_SIDECAR.is_file()
            and RECORDED_COMPARISON.is_file()
        ):
            self.skipTest("073137 world-frame inputs are not in this checkout")
        sidecar = json.loads(RECORDED_SIDECAR.read_text())
        self.assertEqual(sidecar["reference"]["frame"], 2)
        self.assertEqual(sidecar["reference"]["timestamp_ns"], RECORDED_ANCHOR_STAMP)
        self.assertEqual(
            tuple(sidecar["translation_world_from_camera_m"]), RECORDED_ANCHOR_CENTER
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            poses = {
                0: (np.eye(3), np.zeros(3)),
                2: (rot_z(10.0), np.array([1.0, 2.0, 3.0])),
                10: (rot_z(20.0), np.array([1.5, 2.5, 3.5])),
            }
            payload = reconstruction_payload(poses)
            payload["recording"] = "20261119_073137.db3"
            summary = import_sfm(
                RECORDED_DATASET,
                write_json(root / "reconstruction.json", payload),
                RECORDED_SIDECAR,
                RECORDED_COMPARISON,
                root / "published",
            )
            saved = read_rows(root / "published" / "sfm_world.csv")
            rows = {int(row["frame"]): row for row in saved}
        self.assertTrue(summary["synthetic_fixture"])
        self.assertEqual(summary["anchor_frame"], 2)
        self.assertEqual(summary["anchor_timestamp_ns"], RECORDED_ANCHOR_STAMP)
        self.assertTrue(
            np.allclose(summary["anchor_camera_center_m"], RECORDED_ANCHOR_CENTER, atol=1e-8)
        )
        self.assertEqual(rows[2]["timestamp_ns"], str(RECORDED_ANCHOR_STAMP))
        self.assertNotIn(0, summary["scored_frames"])
        self.assertIn(10, summary["scored_frames"])
        self.assertIsNone(summary["rotation_differences_deg"])
        self.assertIn("verifiable", summary["rotation_reason"])
        self.assertTrue(summary["imu_uses_rgbd_assistance"])
        self.assertIn(0, rows)
        raw = float(np.linalg.norm(poses[2][1] - poses[10][1]))
        got = float(
            np.linalg.norm(
                np.array([float(rows[2][f"world_{axis}_m"]) for axis in "xyz"])
                - np.array([float(rows[10][f"world_{axis}_m"]) for axis in "xyz"])
            )
        )
        self.assertAlmostEqual(got, raw, places=8)
        self.assertFalse(RECORDED_OUT.exists())

    def test_missing_recorded_pose_file_does_not_create_output(self) -> None:
        if not RECORDED_DATASET.is_dir():
            self.skipTest("073137 extract is not in this checkout")
        existed = RECORDED_OUT.exists()
        missing = REPO / "out/analysis/sfm/missing-reconstruction.json"
        buffer = StringIO()
        with redirect_stderr(buffer):
            code = main(
                [
                    "--dataset",
                    str(RECORDED_DATASET),
                    "--sfm",
                    str(missing),
                    "--world-frame",
                    str(RECORDED_SIDECAR),
                    "--comparison",
                    str(RECORDED_COMPARISON),
                    "--out",
                    str(RECORDED_OUT),
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("missing SfM poses", buffer.getvalue())
        self.assertIn("not per-frame poses", buffer.getvalue())
        self.assertEqual(RECORDED_OUT.exists(), existed)


def write_dataset(root: Path, stamps: tuple[tuple[int, int], ...]) -> Path:
    dataset = root / RECORDING
    dataset.mkdir()
    with (dataset / "rgb_timestamps.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "filename", "global_timestamp_ns"])
        for index, stamp in stamps:
            writer.writerow([index, f"{index:06d}.png", stamp])
    return dataset


def sidecar_payload(rotation: np.ndarray, center: np.ndarray) -> dict[str, object]:
    return {
        "format": "grassvio-world-frame-v1",
        "recording": RECORDING,
        "position_unit": "m",
        "reference": {"frame": ANCHOR_FRAME, "timestamp_ns": ANCHOR_STAMP},
        "rotation_world_from_camera": rotation.tolist(),
        "translation_world_from_camera_m": center.tolist(),
    }


def metric_scale() -> dict[str, object]:
    return {
        "status": "estimated",
        "points": 40,
        "scale_m_per_unit": 2.5,
        "relative_median_absolute_deviation": 0.04,
        "source": "first_frame_registered_depth_only",
        "usable": True,
    }


def reconstruction_payload(source: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict[str, object]:
    frames = sorted(source)
    payload: dict[str, object] = {
        "recording": f"{RECORDING}.db3",
        "synthetic_fixture": True,
        "registered_frames": frames,
        "poses_camera_to_world": [camera_matrix(*source[frame]).tolist() for frame in frames],
        "pose_units": "metres_from_initial_depth",
        "metric_scale": metric_scale(),
        "depth_used_in_pose_or_bundle_fit": False,
        "imu_used_in_reconstruction": False,
        "source_fingerprint": "synthetic-fixture",
        "upstream_commit": "synthetic-not-a-recording",
    }
    stamp_table = dict(STAMPS)
    if all(frame in stamp_table for frame in frames):
        payload["timestamps_ns"] = [stamp_table[frame] for frame in frames]
    return payload


def write_comparison(
    path: Path,
    world: dict[int, tuple[np.ndarray, np.ndarray]],
    world_rotation: np.ndarray,
) -> Path:
    offsets = {
        7: {
            RGBD_SOURCE: np.array([0.03, 0.0, 0.0]),
            IMU_SOURCE: np.array([0.0, -0.04, 0.0]),
        },
        9: {
            RGBD_SOURCE: np.array([0.0, 0.0, 0.05]),
            IMU_SOURCE: np.array([0.02, 0.02, 0.02]),
        },
    }
    rows: list[dict[str, object]] = []
    frames = [*world, 11]
    for frame in frames:
        pose_frame = frame if frame in world else 7
        center, rotation = world[pose_frame]
        for source in (RGBD_SOURCE, IMU_SOURCE):
            position = center + offsets.get(frame, {}).get(source, np.zeros(3))
            attitude = rotation if source == RGBD_SOURCE else rot_z(90.0) @ rotation
            if frame == 11:
                attitude = world_rotation
            rows.append(position_row(source, frame, dict(STAMPS)[frame], position, attitude))
    return write_rows(path, rows)


def comparison_rows(
    world: dict[int, tuple[np.ndarray, np.ndarray]], rotation: np.ndarray
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for frame, (center, attitude) in world.items():
        for source in (RGBD_SOURCE, IMU_SOURCE):
            rows.append(position_row(source, frame, dict(STAMPS)[frame], center, attitude))
    rows.extend(
        position_row(source, 11, dict(STAMPS)[11], rotation @ np.array([0.2, 0.0, 0.0]), rotation)
        for source in (RGBD_SOURCE, IMU_SOURCE)
    )
    return rows


def position_row(
    source: str,
    frame: int,
    stamp: int,
    center: np.ndarray,
    rotation: np.ndarray,
) -> dict[str, object]:
    row: dict[str, object] = {
        "source": source,
        "frame": frame,
        "timestamp_ns": stamp,
        "coordinate_frame": "grassvio-world-frame-v1",
    }
    for axis, value in zip("xyz", center, strict=True):
        row[f"world_{axis}_m"] = format(float(value), ".17g")
    for index, value in enumerate(rotation.reshape(-1)):
        row[f"world_from_camera_r{index // 3}{index % 3}"] = format(float(value), ".17g")
    return row


def write_rows(path: Path, rows: list[dict[str, object]] | list[dict[str, str]]) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload) + "\n")
    return path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def matrix_from_row(row: dict[str, str]) -> np.ndarray:
    return np.array(
        [
            [float(row[f"world_from_camera_r{i}{j}"]) for j in range(3)]
            for i in range(3)
        ]
    )


if __name__ == "__main__":
    unittest.main()
