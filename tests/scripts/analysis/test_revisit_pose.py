# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# pyright: reportUnknownMemberType=false
"""Frame-pair verification uses the existing RGB-D pose path and reports why it stopped."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.geometry import euler_rotation
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.pnp import MIN_POINTS, PoseEstimate, pose_error
from channels.rgbd.trajectory.odometry import REASON_DEPTH_POINTS, REASON_IMAGE, REASON_MATCHES
from scripts.analysis.rgbd.trajectory.revisit_pose import (
    REASON_SOURCE_DEPTH_GAP,
    REASON_SOURCE_DEPTH_IMAGE,
    check_recording_pair,
    color_depth_mm,
    main,
    verify_geometry,
    write_label_table,
    write_pair,
)


def _matches(
    rotation: np.ndarray,
    translation: np.ndarray,
    camera_matrix: np.ndarray,
    count: int = 80,
) -> list[MatchPair]:
    """Planar correspondences shared with tests/test_vo.py."""
    rng = np.random.default_rng(3)
    pairs: list[MatchPair] = []
    for index in range(count):
        u = float(rng.uniform(80, 560))
        v = float(rng.uniform(80, 400))
        ray = np.linalg.inv(camera_matrix) @ np.array([u, v, 1.0])
        point_b = rotation @ ray + translation
        projected = camera_matrix @ point_b
        pairs.append(
            {
                "index_a": index,
                "index_b": index,
                "x_a": u,
                "y_a": v,
                "x_b": float(projected[0] / projected[2]),
                "y_b": float(projected[1] / projected[2]),
            }
        )
    return pairs


def _recording(
    root: Path,
    *,
    source_gap_ns: int = 10_000_000,
    target_gap_ns: int = 10_000_000,
    write_rgb: bool = True,
    write_depth: bool = True,
) -> None:
    """Index 9 is the first CSV row and the later frame. Index 2 is earlier."""
    rgb = root / "rgb"
    depth = root / "depth"
    rgb.mkdir()
    depth.mkdir()
    color_rows = [
        {"index": "9", "filename": "000009.png", "global_timestamp_ns": "8000000000"},
        {"index": "2", "filename": "000002.png", "global_timestamp_ns": "5000000000"},
    ]
    depth_rows = [
        {
            "index": "9",
            "filename": "000009.png",
            "global_timestamp_ns": str(8_000_000_000 + target_gap_ns),
        },
        {
            "index": "2",
            "filename": "000002.png",
            "global_timestamp_ns": str(5_000_000_000 + source_gap_ns),
        },
    ]
    _write_csv(root / "rgb_timestamps.csv", color_rows)
    _write_csv(root / "depth_timestamps.csv", depth_rows)
    (root / "metadata.json").write_text(
        '{"streams": {"depth": {"depth_units": "0.001000"}}}\n',
        encoding="utf-8",
    )
    image = np.zeros((480, 640), dtype=np.uint8)
    raw_depth = np.full((480, 640), 1000, dtype=np.uint16)
    for name in ("000002.png", "000009.png"):
        if write_rgb:
            cv2.imwrite(str(rgb / name), image)
        if write_depth:
            cv2.imwrite(str(depth / name), raw_depth)


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("index", "filename", "global_timestamp_ns"),
        )
        writer.writeheader()
        writer.writerows(rows)  # pyright: ignore[reportArgumentType]


class LoopGeometryTests(unittest.TestCase):
    def test_known_motion_keeps_units_and_camera_center_direction(self) -> None:
        rotation = euler_rotation((2.0, -3.0, 5.0))
        translation = np.array([0.04, -0.02, 0.06])
        camera = COLOR.matrix()
        depth = np.full((480, 640), 1000, dtype=np.uint16)
        geometry = verify_geometry(
            _matches(rotation, translation, camera),
            depth,
            depth,
            camera,
            depth.shape,
        )
        estimate = PoseEstimate(
            geometry.ratio_matches,
            geometry.with_depth,
            geometry.inliers,
            geometry.rotation,
            geometry.translation,
            geometry.reprojection_px,
            geometry.depth_check_m,
            geometry.depth_check_count,
        )
        error = pose_error(estimate, rotation, translation)
        assert error is not None
        assert geometry.rotation is not None
        assert geometry.translation is not None
        assert geometry.camera_center_m is not None
        self.assertLess(error.rotation_deg, 0.05)
        self.assertLess(error.translation_m, 0.002)
        manual = -geometry.rotation.T @ geometry.translation
        np.testing.assert_allclose(geometry.camera_center_m, manual, atol=1e-12)
        self.assertGreater(float(np.linalg.norm(geometry.camera_center_m - translation)), 1e-3)
        self.assertGreater(geometry.depth_check_count or 0, 0)
        self.assertFalse(geometry.concentrated)

    def test_identity_depth_check_uses_millimeters(self) -> None:
        camera = COLOR.matrix()
        depth = np.full((480, 640), 1000, dtype=np.uint16)
        geometry = verify_geometry(
            _matches(np.eye(3), np.zeros(3), camera, count=12),
            depth,
            depth,
            camera,
            depth.shape,
        )
        self.assertTrue(geometry.success)
        self.assertEqual(geometry.depth_check_count, geometry.inliers)
        self.assertIsNotNone(geometry.depth_check_m)
        assert geometry.depth_check_m is not None
        self.assertLess(geometry.depth_check_m, 1e-6)

    def test_pose_can_succeed_without_target_depth(self) -> None:
        camera = COLOR.matrix()
        depth = np.full((480, 640), 1000, dtype=np.uint16)
        geometry = verify_geometry(
            _matches(np.eye(3), np.zeros(3), camera, count=12),
            depth,
            None,
            camera,
            depth.shape,
        )
        self.assertTrue(geometry.success)
        self.assertIsNone(geometry.depth_check_count)
        self.assertIsNone(geometry.depth_check_m)

    def test_too_few_matches_and_zero_depth_name_the_failure(self) -> None:
        camera = COLOR.matrix()
        depth = np.full((480, 640), 1000, dtype=np.uint16)
        short = verify_geometry(
            _matches(np.eye(3), np.zeros(3), camera, count=4),
            depth,
            depth,
            camera,
            depth.shape,
        )
        self.assertFalse(short.success)
        self.assertEqual(short.reason, REASON_MATCHES)
        self.assertIsNone(short.rotation)
        self.assertLess(short.ratio_matches, MIN_POINTS)
        empty = verify_geometry(
            _matches(np.eye(3), np.zeros(3), camera, count=12),
            np.zeros_like(depth),
            depth,
            camera,
            depth.shape,
        )
        self.assertEqual(empty.reason, REASON_DEPTH_POINTS)
        self.assertEqual(empty.with_depth, 0)
        self.assertIsNone(empty.rotation)

    def test_color_depth_stays_in_millimeters_after_one_alignment(self) -> None:
        raw = np.zeros((COLOR.height, COLOR.width), dtype=np.uint16)
        raw[200:280, 280:360] = 1000
        original = raw.copy()
        millimeters = color_depth_mm(raw, 0.001)
        np.testing.assert_array_equal(raw, original)
        positive = millimeters[millimeters > 0]
        self.assertGreater(float(np.median(positive)), 900.0)
        self.assertLess(float(np.median(positive)), 1100.0)
        half = color_depth_mm(raw, 0.0005)
        scaled = half[half > 0]
        self.assertGreater(float(np.median(scaled)), 450.0)
        self.assertLess(float(np.median(scaled)), 550.0)


class LoopFrameTests(unittest.TestCase):
    def test_index_lookup_uses_the_frame_number_and_accepts_a_40_ms_depth_gap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _recording(root, source_gap_ns=40_000_000, target_gap_ns=40_000_000)
            result = check_recording_pair(root, 2, 9)
        self.assertEqual(result.filename_a, "000002.png")
        self.assertEqual(result.filename_b, "000009.png")
        self.assertEqual(result.time_a_s, 0.0)
        self.assertAlmostEqual(result.time_b_s or 0.0, 3.0)
        self.assertAlmostEqual(result.gap_s or 0.0, 3.0)
        self.assertEqual(result.reason, REASON_MATCHES)
        self.assertEqual(result.source_depth_status, "ok")
        self.assertAlmostEqual(result.source_depth_gap_ms or 0.0, 40.0)
        self.assertIn("geometric verification failed", result.summary())
        self.assertIn("Fewer than 6", result.summary())

    def test_depth_beyond_40_ms_and_missing_inputs_are_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _recording(root, source_gap_ns=40_000_001)
            late = check_recording_pair(root, 2, 9)
            same = check_recording_pair(root, 2, 2)
            missing = check_recording_pair(root, 2, 4)
        self.assertEqual(late.reason, REASON_SOURCE_DEPTH_GAP)
        self.assertGreater(late.source_depth_gap_ms or 0.0, 40.0)
        self.assertEqual(late.geometry.sift_points_a if late.geometry else None, 0)
        self.assertIsNone(late.geometry.rotation if late.geometry else None)
        self.assertTrue(same.reason.startswith("same_frame"))
        self.assertIn("same RGB index", same.summary())
        self.assertIsNone(same.geometry)
        self.assertEqual(missing.reason, "missing_frame: 4")
        self.assertIn("4", missing.summary())

    def test_missing_image_and_missing_depth_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _recording(root, write_rgb=False)
            image = check_recording_pair(root, 2, 9)
        self.assertTrue(image.reason.startswith(REASON_IMAGE))
        self.assertIn("000002.png", image.summary())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _recording(root, write_depth=False)
            depth = check_recording_pair(root, 2, 9)
        self.assertEqual(depth.reason, REASON_SOURCE_DEPTH_IMAGE)
        self.assertEqual(depth.geometry.ratio_matches if depth.geometry else None, 0)
        self.assertIn("depth image cannot be read", depth.summary())

    def test_target_depth_gap_is_kept_when_matches_are_insufficient(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _recording(root, source_gap_ns=1_000_000, target_gap_ns=50_000_000)
            result = check_recording_pair(root, 2, 9)
        self.assertEqual(result.reason, REASON_MATCHES)
        self.assertEqual(result.target_depth_status, "depth_time_gap")
        self.assertAlmostEqual(result.target_depth_gap_ms or 0.0, 50.0)

    def test_cli_writes_the_failure_without_inventing_a_pose(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "recording"
            dataset.mkdir()
            _recording(dataset)
            output = root / "out"
            code = main(["--dataset", str(dataset), "--a", "2", "--b", "9", "--out", str(output)])
            selection = root / "selection.csv"
            selection.write_text(
                "pair_id,frame_a,frame_b,gap_s,human_label,same_place,same_pose\n"
                "blank,2,9,3.0,different_scene,no,no\n",
                encoding="utf-8",
            )
            table = root / "comparison.csv"
            write_label_table(selection, [output], table)
            with table.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            with (output / "result.csv").open(encoding="utf-8") as handle:
                result_row = next(csv.DictReader(handle))
            self.assertEqual(code, 0)
            self.assertTrue((output / "summary.txt").is_file())
            self.assertTrue((output / "matches.png").is_file())
            self.assertEqual(result_row["frame_a"], "2")
            self.assertEqual(result_row["tx_m"], "")
            self.assertEqual(result_row["status"], "geometric verification failed")
            self.assertEqual(result_row["min_points"], str(MIN_POINTS))
            self.assertEqual(rows[0]["human_label"], "different_scene")
            self.assertEqual(rows[0]["geometric_status"], "geometric verification failed")
            self.assertEqual(
                main(
                    [
                        "--dataset",
                        str(root / "missing"),
                        "--a",
                        "1",
                        "--b",
                        "2",
                        "--out",
                        str(output),
                    ]
                ),
                1,
            )

    def test_same_frame_output_has_no_match_figure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _recording(root)
            result = check_recording_pair(root, 9, 9)
            output = root / "pair"
            write_pair(result, output)
            summary = (output / "summary.txt").read_text(encoding="utf-8")
            self.assertFalse((output / "matches.png").exists())
        self.assertIn("same RGB index", summary)


if __name__ == "__main__":
    unittest.main()
