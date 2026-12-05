# Third-party stubs type OpenCV, NumPy, Matplotlib, or SciPy values as Unknown.
# Tests call helpers that the production module keeps private.
# Call sites pass plain fixture rows or tuples where the signature names a narrower record.
# pyright: reportArgumentType=false, reportCallIssue=false, reportPrivateUsage=false, reportUnknownMemberType=false
"""Pose accumulation and the shared visual-inertial alignment table."""

from __future__ import annotations

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np

from channels.calibration import motion_imu_to_color
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.trajectory.odometry import camera_center, compose_pose
from extract.frames import Frame
from scripts.analysis.imu.commands import trajectory_main, write_trajectory
from scripts.analysis.visual_inertial.align import (
    INTEGRATION_VERSION,
    PAIR_FIELDS,
    AlignmentTable,
    PairMotion,
    RelativeStep,
    _cached_visual,
    _integration_version,
    chain_centers,
    ensure_alignment,
    imu_pose_in_color,
    load_alignment,
)
from tests.world_frame_fixture import write_world_frame

_SECOND_NS = 1_000_000_000
_NAME = "same_recording"
_STAMPS = ((0, 100), (1, 200), (2, 300))
_CACHED_X_M = 1.25


def _rotation_x(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def _rotation_z(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


class ChainTests(unittest.TestCase):
    def test_three_frames_compose_then_take_the_camera_center(self) -> None:
        rotation_1 = _rotation_z(90.0)
        translation_1 = -rotation_1 @ np.array([1.0, 0.0, 0.0])
        rotation_2 = np.eye(3)
        translation_2 = np.array([0.0, 0.0, -0.5])
        rotation_3 = _rotation_x(90.0)
        translation_3 = -rotation_3 @ np.array([0.2, 0.0, 0.0])
        steps = (
            RelativeStep(4, 5, 100, 200, rotation_1, translation_1),
            RelativeStep(5, 6, 200, 300, rotation_2, translation_2),
            RelativeStep(6, 7, 300, 400, rotation_3, translation_3),
        )
        centers = chain_centers(steps)
        self.assertEqual([item.frame for item in centers], [4, 5, 6, 7])
        self.assertEqual([item.timestamp_ns for item in centers], [100, 200, 300, 400])
        np.testing.assert_allclose(centers[1].center_m, [1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(centers[2].center_m, [1.0, 0.0, 0.5], atol=1e-12)
        composed = (
            _transform(rotation_3, translation_3)
            @ _transform(rotation_2, translation_2)
            @ _transform(rotation_1, translation_1)
        )
        expected = camera_center(composed[:3, :3], composed[:3, 3])
        np.testing.assert_allclose(centers[3].center_m, expected, atol=1e-12)
        np.testing.assert_allclose(centers[3].center_m, [1.0, -0.2, 0.5], atol=1e-12)
        origin = composed @ np.array([*centers[3].center_m, 1.0])
        np.testing.assert_allclose(origin[:3], 0.0, atol=1e-12)
        reversed_pose = (
            _transform(rotation_1, translation_1)
            @ _transform(rotation_2, translation_2)
            @ _transform(rotation_3, translation_3)
        )
        reversed_center = camera_center(reversed_pose[:3, :3], reversed_pose[:3, 3])
        self.assertGreater(float(np.linalg.norm(reversed_center - expected)), 1e-3)
        rotation, translation = np.eye(3), np.zeros(3)
        for step in steps:
            assert step.rotation is not None and step.translation is not None
            rotation, translation = compose_pose(
                step.rotation, step.translation, rotation, translation
            )
        np.testing.assert_allclose(camera_center(rotation, translation), expected, atol=1e-12)

    def test_a_missing_pose_stops_the_chain(self) -> None:
        step = RelativeStep(0, 1, 10, 20, np.eye(3), np.array([-1.0, 0.0, 0.0]))
        gap = RelativeStep(1, 2, 20, 30, None, None)
        later = RelativeStep(2, 3, 30, 40, np.eye(3), np.array([0.0, -1.0, 0.0]))
        centers = chain_centers((step, gap, later))
        self.assertEqual([item.frame for item in centers], [0, 1])
        np.testing.assert_allclose(centers[1].center_m, [1.0, 0.0, 0.0], atol=1e-12)


class TableTests(unittest.TestCase):
    def test_pairs_match_by_timestamp_and_missing_stays_blank(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "aligned_pairs.csv"
            first = {name: "" for name in PAIR_FIELDS}
            second = {name: "" for name in PAIR_FIELDS}
            first.update(
                {
                    "recording": "demo",
                    "pair_index": "1",
                    "frame_a": "2",
                    "frame_b": "3",
                    "t0_ns": "500",
                    "t1_ns": "800",
                    "imu_status": "missing",
                    "imu_reason": "gyro.csv and accel.csv do not both cover this RGB interval",
                    "visual_status": "ok",
                    "visual_reason": "",
                    "coordinate_frame": "color",
                    "extrinsic_applications": "1",
                    "vo_tx": "0.01",
                    "vo_ty": "0",
                    "vo_tz": "0",
                }
            )
            for row in range(3):
                for col in range(3):
                    first[f"vo_r{row}{col}"] = "1" if row == col else "0"
            second.update(
                {
                    "recording": "demo",
                    "pair_index": "0",
                    "frame_a": "0",
                    "frame_b": "1",
                    "t0_ns": "100",
                    "t1_ns": "400",
                    "imu_status": "ok",
                    "visual_status": "missing",
                    "visual_reason": "SIFT RGB-D pose failed",
                    "coordinate_frame": "color",
                    "extrinsic_applications": "1",
                    "imu_tx": "-0.2",
                    "imu_ty": "0",
                    "imu_tz": "0",
                }
            )
            for row in range(3):
                for col in range(3):
                    second[f"imu_r{row}{col}"] = "1" if row == col else "0"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
                writer.writeheader()
                writer.writerow(first)
                writer.writerow(second)
            table = load_alignment(path)
            by_time = table.by_interval()
            self.assertIsNone(by_time[(500, 800)].imu_rotation)
            self.assertEqual(
                by_time[(500, 800)].imu_reason,
                "gyro.csv and accel.csv do not both cover this RGB interval",
            )
            self.assertIsNone(by_time[(100, 400)].visual_rotation)
            self.assertIsNone(by_time.get((999, 1000)))
            np.testing.assert_allclose(by_time[(100, 400)].imu_translation, [-0.2, 0.0, 0.0])

    def test_an_old_table_is_not_the_current_integration(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "aligned_pairs.csv"
            row = {name: "" for name in PAIR_FIELDS if name != "integration"}
            row.update(
                {
                    "recording": "demo",
                    "pair_index": "0",
                    "frame_a": "0",
                    "frame_b": "1",
                    "t0_ns": "1",
                    "t1_ns": "2",
                    "imu_status": "missing",
                    "visual_status": "missing",
                    "coordinate_frame": "color",
                    "extrinsic_applications": "1",
                }
            )
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            self.assertEqual(_integration_version(path), "")
            row["integration"] = INTEGRATION_VERSION
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            self.assertEqual(_integration_version(path), INTEGRATION_VERSION)

    def test_the_extrinsic_is_applied_once(self) -> None:
        rotation = _rotation_z(90.0)
        translation = np.array([0.1, -0.2, 0.3])
        once_r, once_t = imu_pose_in_color(rotation, translation)
        direct_r, direct_t = motion_imu_to_color(rotation, translation)
        np.testing.assert_allclose(once_r, direct_r, atol=1e-12)
        np.testing.assert_allclose(once_t, direct_t, atol=1e-12)
        _twice_r, twice_t = motion_imu_to_color(once_r, once_t)
        self.assertGreater(float(np.linalg.norm(twice_t - once_t)), 1e-6)


def _rgb(dataset: Path, stamps: tuple[tuple[int, int], ...]) -> None:
    dataset.mkdir(parents=True, exist_ok=True)
    path = dataset / "rgb_timestamps.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("index", "filename", "global_timestamp_ns"))
        writer.writeheader()
        for index, stamp in stamps:
            writer.writerow(
                {
                    "index": str(index),
                    "filename": f"{index:06d}.png",
                    "global_timestamp_ns": str(stamp),
                }
            )


def _pose_fields(row: dict[str, str], prefix: str, tx: float) -> None:
    for r in range(3):
        for c in range(3):
            row[f"{prefix}_r{r}{c}"] = "1" if r == c else "0"
    row[f"{prefix}_tx"] = str(tx)
    row[f"{prefix}_ty"] = "0"
    row[f"{prefix}_tz"] = "0"


def _alignment_csv(directory: Path, stamps: tuple[tuple[int, int], ...]) -> Path:
    """Two intervals. The first has no pose, so the chain starts at frame 1."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "aligned_pairs.csv"
    rows: list[dict[str, str]] = []
    adjacent = zip(stamps[:-1], stamps[1:], strict=True)
    for pair_index, ((frame_a, t0), (frame_b, t1)) in enumerate(adjacent):
        row = {name: "" for name in PAIR_FIELDS}
        row.update(
            {
                "recording": _NAME,
                "pair_index": str(pair_index),
                "frame_a": str(frame_a),
                "frame_b": str(frame_b),
                "t0_ns": str(t0),
                "t1_ns": str(t1),
                "imu_status": "missing" if pair_index == 0 else "ok",
                "visual_status": "missing" if pair_index == 0 else "ok",
                "coordinate_frame": "color",
                "extrinsic_applications": "1",
                "integration": INTEGRATION_VERSION,
            }
        )
        if pair_index != 0:
            _pose_fields(row, "imu", -_CACHED_X_M)
            _pose_fields(row, "vo", -_CACHED_X_M)
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _shift(stamps: tuple[tuple[int, int], ...], delta_ns: int) -> tuple[tuple[int, int], ...]:
    return tuple((index, stamp + delta_ns) for index, stamp in stamps)


class AlignmentCacheTests(unittest.TestCase):
    def test_identical_rgb_intervals_reuse_the_cache(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = root / _NAME
            _rgb(dataset, _STAMPS)
            cache = _alignment_csv(root / "alignment", _STAMPS)
            original = cache.read_bytes()

            def refuse(dataset: Path, directory: Path) -> None:
                raise AssertionError(f"refit was called for {dataset} in {directory}")

            with patch("scripts.analysis.visual_inertial.align._write_alignment", refuse):
                table = ensure_alignment(dataset, cache.parent)
            self.assertEqual(cache.read_bytes(), original)
            self.assertEqual(
                [(pair.frame_a, pair.t0_ns) for pair in table.pairs],
                [(0, 100), (1, 200)],
            )

    def test_shifted_timestamps_are_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = root / "shifted" / _NAME
            _rgb(dataset, _shift(_STAMPS, _SECOND_NS))
            cache = _alignment_csv(root / "alignment", _STAMPS)
            original = cache.read_bytes()
            with self.assertRaises(FeatureError) as raised:
                ensure_alignment(dataset, cache.parent)
            self.assertIn("do not match", str(raised.exception))
            self.assertIn("was left unchanged", str(raised.exception))
            self.assertEqual(cache.read_bytes(), original)

    def test_a_different_frame_count_is_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = root / _NAME
            _rgb(dataset, _STAMPS[:2])
            cache = _alignment_csv(root / "alignment", _STAMPS)
            original = cache.read_bytes()
            with self.assertRaises(FeatureError) as raised:
                ensure_alignment(dataset, cache.parent)
            self.assertIn("do not match", str(raised.exception))
            self.assertIn("was left unchanged", str(raised.exception))
            self.assertEqual(cache.read_bytes(), original)

    def test_a_different_interval_is_fit_again_from_the_current_input(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = root / _NAME
            shifted = _shift(_STAMPS, _SECOND_NS)
            _rgb(dataset, shifted)
            for name in ("gyro.csv", "accel.csv", "depth_timestamps.csv"):
                (dataset / name).write_text("column\n", encoding="utf-8")
            cache = _alignment_csv(root / "alignment", _STAMPS)
            seen: list[Path] = []

            def refit(dataset: Path, directory: Path) -> None:
                seen.append(dataset)
                _alignment_csv(directory, shifted)

            with patch("scripts.analysis.visual_inertial.align._write_alignment", refit):
                table = ensure_alignment(dataset, cache.parent)
            self.assertEqual(seen, [dataset])
            self.assertEqual(table.pairs[0].t0_ns, 100 + _SECOND_NS)
            self.assertNotEqual(table.pairs[0].t0_ns, 100)

    def test_saved_sift_poses_must_match_the_current_frame_pair(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = _alignment_csv(Path(raw), _STAMPS)
            current = [Frame(index, f"{index:06d}.png", stamp) for index, stamp in _STAMPS]
            stored = _cached_visual(path, current)
            self.assertIsNotNone(stored)
            assert stored is not None
            self.assertIsNotNone(stored[1][2])
            shifted = [
                Frame(index, f"{index:06d}.png", stamp + _SECOND_NS) for index, stamp in _STAMPS
            ]
            renumbered = [Frame(index + 5, f"{index:06d}.png", stamp) for index, stamp in _STAMPS]
            self.assertIsNone(_cached_visual(path, shifted))
            self.assertIsNone(_cached_visual(path, renumbered))


class TrajectoryCacheTests(unittest.TestCase):
    def test_identical_input_reuses_the_cached_imu_positions(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = root / "extract" / _NAME
            _rgb(dataset, _STAMPS)
            write_world_frame(dataset, 1, _STAMPS[1][1])
            cache = _alignment_csv(root / "alignment" / _NAME, _STAMPS)
            original = cache.read_bytes()
            output = root / "trajectory"

            def alignment_dir(recording: str) -> Path:
                return root / "alignment" / recording

            with patch(
                "scripts.analysis.visual_inertial.align.default_alignment_dir", alignment_dir
            ):
                code = trajectory_main(["--input", str(dataset), "--out", str(output)])
            self.assertEqual(code, 0)
            self.assertEqual(cache.read_bytes(), original)
            with (output / "trajectory.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["timestamp_ns"], "100")
            self.assertEqual(rows[0]["position"], "unavailable")
            self.assertEqual(rows[2]["timestamp_ns"], "300")
            self.assertAlmostEqual(float(rows[2]["world_y_m"]), -_CACHED_X_M)

    def test_imu_trajectory_does_not_put_cached_positions_on_new_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = root / "shifted" / _NAME
            shifted = _shift(_STAMPS, _SECOND_NS)
            _rgb(dataset, shifted)
            cache = _alignment_csv(root / "alignment" / _NAME, _STAMPS)
            original = cache.read_bytes()
            output = root / "trajectory"

            def alignment_dir(recording: str) -> Path:
                return root / "alignment" / recording

            errors = io.StringIO()
            with (
                patch(
                    "scripts.analysis.visual_inertial.align.default_alignment_dir", alignment_dir
                ),
                redirect_stderr(errors),
            ):
                code = trajectory_main(["--input", str(dataset), "--out", str(output)])
            self.assertEqual(code, 2)
            self.assertIn("do not match", errors.getvalue())
            self.assertIn("was left unchanged", errors.getvalue())
            self.assertEqual(cache.read_bytes(), original)
            written = list(output.glob("**/trajectory.csv"))
            self.assertEqual(written, [])

    def test_the_same_frame_with_a_different_timestamp_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = root / _NAME
            _rgb(dataset, _shift(_STAMPS, _SECOND_NS))
            rotation = np.eye(3)
            translation = np.array([-_CACHED_X_M, 0.0, 0.0])
            table = AlignmentTable(
                _NAME,
                (
                    PairMotion(
                        1,
                        1,
                        2,
                        200,
                        300,
                        "ok",
                        "",
                        rotation,
                        translation,
                        "ok",
                        "",
                        rotation,
                        translation,
                    ),
                ),
                root,
                "",
            )
            output = root / "trajectory"
            with (
                patch("scripts.analysis.imu.commands.ensure_alignment", return_value=table),
                self.assertRaises(FeatureError) as raised,
            ):
                write_trajectory(dataset, output, None, None)
            message = str(raised.exception)
            self.assertIn("frame 1", message)
            self.assertIn(str(200 + _SECOND_NS), message)
            self.assertIn("200", message)
            self.assertFalse((output / "trajectory.csv").is_file())


if __name__ == "__main__":
    unittest.main()
