# Call sites pass plain fixture rows or tuples where the signature names a narrower record.
# pyright: reportArgumentType=false
"""Trajectory composition, failed-frame reattachment, and recorded-frame wiring."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from channels.calibration import COLOR, motion_imu_to_color
from channels.geometry import euler_rotation
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.pose.pairs import pose_frames
from channels.rgbd.pose.pnp import PoseEstimate
from channels.rgbd.reliability.scoring import PredictedMotion
from channels.rgbd.trajectory.odometry import (
    REASON_BRIDGE,
    REASON_DEPTH_GAP,
    SELECTION_LABEL,
    StepEstimate,
    bridge_flags,
    camera_center,
    chain_frames,
    color_motion,
    compose_pose,
    endpoint_distance,
    estimate_feature_pose,
    failure_reason,
    main,
    match_method,
    run,
    sample_frames,
    write_trajectory_plot,
)
from extract.frames import Frame
from extract.timestamps import depth_row_for_rgb, load_stamp_table
from tests.world_frame_fixture import write_world_frame


def _step(
    ok: bool,
    rotation: np.ndarray | None = None,
    translation: np.ndarray | None = None,
    reason: str = "",
) -> StepEstimate:
    return StepEstimate(ok, reason, 20, 20, 12, rotation, translation, 0.4)


def _transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return pose


def _scene(shift: int = 0) -> np.ndarray:
    """Unique blobs. A horizontal shift has one metric translation, Z * shift / fx."""
    image = np.full((COLOR.height, COLOR.width), 20, dtype=np.uint8)
    rng = np.random.default_rng(1)
    for _ in range(120):
        x = int(rng.integers(30, 610))
        y = int(rng.integers(30, 450))
        radius = int(rng.integers(5, 14))
        shade = int(rng.integers(100, 255))
        cv2.circle(image, (x, y), radius, shade, thickness=-1)
    if shift == 0:
        return image
    moved = np.full_like(image, 20)
    moved[:, shift:] = image[:, :-shift]
    return moved


def _write_frames(folder: Path, images: list[np.ndarray], depth_gap_ns: int = 0) -> None:
    rgb = folder / "rgb"
    depth = folder / "depth"
    rgb.mkdir()
    depth.mkdir()
    color_rows: list[dict[str, object]] = []
    depth_rows: list[dict[str, object]] = []
    for index, image in enumerate(images):
        name = f"{index:06d}.png"
        cv2.imwrite(str(rgb / name), image)
        cv2.imwrite(str(depth / name), np.full(image.shape, 1000, dtype=np.uint16))
        color_rows.append(
            {"index": index, "filename": name, "global_timestamp_ns": index * 33_000_000}
        )
        depth_rows.append(
            {
                "index": index,
                "filename": name,
                "global_timestamp_ns": index * 33_000_000 + depth_gap_ns,
            }
        )
    _write_table(folder / "rgb_timestamps.csv", color_rows)
    _write_table(folder / "depth_timestamps.csv", depth_rows)
    write_world_frame(folder, 0, 0)


def _write_table(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "filename", "global_timestamp_ns"])
        writer.writeheader()
        writer.writerows(rows)


def _direct_translation(dataset: Path, source_index: int, target_index: int) -> np.ndarray:
    frames = load_stamp_table(dataset / "rgb_timestamps.csv")
    depth_rows = load_stamp_table(dataset / "depth_timestamps.csv")
    source = frames[source_index]
    target = frames[target_index]
    partner = depth_row_for_rgb(depth_rows, int(source["global_timestamp_ns"]))
    if partner is None:
        raise AssertionError("depth partner missing")
    gray_a = cv2.imread(str(dataset / "rgb" / source["filename"]), cv2.IMREAD_GRAYSCALE)
    gray_b = cv2.imread(str(dataset / "rgb" / target["filename"]), cv2.IMREAD_GRAYSCALE)
    depth = cv2.imread(str(dataset / "depth" / partner[0]["filename"]), cv2.IMREAD_UNCHANGED)
    if gray_a is None or gray_b is None or depth is None:
        raise AssertionError("frame image missing")
    _kept, estimate = pose_frames("orb", gray_a, gray_b, align_depth_to_color(depth))
    if not estimate.ok or estimate.translation is None:
        raise AssertionError("direct pose failed")
    return np.asarray(estimate.translation, dtype=np.float64)


class PoseCompositionTests(unittest.TestCase):
    def test_relative_poses_compose_as_tba_times_ta0(self) -> None:
        rotation_a0 = euler_rotation((10.0, -20.0, 30.0))
        translation_a0 = np.array([0.2, -0.1, 0.4])
        rotation_ba = euler_rotation((5.0, 15.0, -25.0))
        translation_ba = np.array([-0.3, 0.05, 0.2])
        rotation, translation = compose_pose(
            rotation_ba, translation_ba, rotation_a0, translation_a0
        )
        combined = _transform(rotation_ba, translation_ba) @ _transform(rotation_a0, translation_a0)
        np.testing.assert_allclose(rotation, combined[:3, :3])
        np.testing.assert_allclose(translation, combined[:3, 3])
        center = camera_center(rotation, translation)
        origin = combined @ np.array([center[0], center[1], center[2], 1.0])
        np.testing.assert_allclose(origin[:3], 0.0, atol=1e-12)
        point = np.array([0.4, -0.2, 1.5, 1.0])
        np.testing.assert_allclose(combined @ point, _transform(rotation, translation) @ point)

    def test_failure_reasons_follow_the_pose_estimator(self) -> None:
        few = PoseEstimate(3, 0, 0, None, None, None, None)
        shallow = PoseEstimate(10, 2, 0, None, None, None, None)
        unsolved = PoseEstimate(10, 8, 0, None, None, None, None)
        self.assertEqual(failure_reason(few), "too_few_matches")
        self.assertEqual(failure_reason(shallow), "too_few_valid_depth")
        self.assertEqual(failure_reason(unsolved), "pose_failed")


class ChainTests(unittest.TestCase):
    def test_failed_frame_retries_from_the_last_success(self) -> None:
        frames = [Frame(index, f"{index}.png", index * 10) for index in range(4)]
        calls: list[tuple[int, int]] = []

        def estimate(source: Frame, target: Frame) -> StepEstimate:
            calls.append((source.index, target.index))
            if target.index == 2:
                return _step(False, reason="too_few_matches")
            if (source.index, target.index) == (0, 1):
                return _step(True, np.eye(3), np.array([1.0, 0.0, 0.0]))
            if (source.index, target.index) == (1, 3):
                return _step(True, np.eye(3), np.array([0.0, 0.0, 1.0]))
            raise AssertionError((source.index, target.index))

        result = chain_frames(frames, estimate, max_bridge_ns=25)
        self.assertEqual([node.index for node in result.nodes], [0, 1, 3])
        self.assertEqual(result.nodes[2].source_index, 1)
        self.assertEqual(calls, [(0, 1), (1, 2), (1, 3)])
        self.assertEqual(bridge_flags(result.nodes, frames), (False, True))
        np.testing.assert_allclose(result.nodes[1].position, [-1.0, 0.0, 0.0])
        np.testing.assert_allclose(result.nodes[2].position, [-1.0, 0.0, -1.0])
        self.assertAlmostEqual(endpoint_distance(result.nodes, 0, 3) or 0.0, np.sqrt(2.0))

    def test_gap_past_the_bridge_does_not_call_the_estimator(self) -> None:
        frames = [Frame(0, "0.png", 0), Frame(1, "1.png", 10), Frame(2, "2.png", 100)]
        calls: list[tuple[int, int]] = []

        def estimate(source: Frame, target: Frame) -> StepEstimate:
            calls.append((source.index, target.index))
            return _step(False, reason="too_few_matches")

        result = chain_frames(frames, estimate, max_bridge_ns=25)
        self.assertEqual(calls, [(0, 1)])
        self.assertEqual(result.attempts[1].reason, REASON_BRIDGE)
        self.assertEqual([node.index for node in result.nodes], [0])
        self.assertIsNone(endpoint_distance(result.nodes, 0, 2))

    def test_stride_keeps_the_last_frame_of_the_range(self) -> None:
        frames = [Frame(index, f"{index}.png", index * 10) for index in range(6)]
        self.assertEqual([frame.index for frame in sample_frames(frames, 2, 0)], [0, 2, 4, 5])
        self.assertEqual([frame.index for frame in sample_frames(frames, 2, 4)], [0, 2, 3])
        self.assertEqual([frame.index for frame in sample_frames(frames, 1, 0)], list(range(6)))

    def test_plot_marks_a_bridged_step(self) -> None:
        nodes = chain_frames(
            [Frame(0, "0.png", 0), Frame(2, "2.png", 20)],
            lambda source, target: _step(True, np.eye(3), np.array([0.1, 0.0, 0.2])),
            max_bridge_ns=50,
        ).nodes
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trajectory.svg"
            write_trajectory_plot(path, nodes, (True,), "demo")
            text = path.read_text()
        self.assertIn("stroke-dasharray", text)
        self.assertIn("Start", text)
        self.assertIn("Last localized frame", text)
        self.assertIn("(m)", text)


class RecordedFrameTests(unittest.TestCase):
    def test_depth_gap_is_a_recorded_failure(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write_frames(root, [_scene(), _scene()], depth_gap_ns=100_000_000)
            summary = run(root, root / "out", command="test")
            with (root / "out" / "attempts.csv").open(newline="") as handle:
                attempts = list(csv.DictReader(handle))
        self.assertEqual(summary.status, "partial")
        self.assertIsNone(summary.distance_m)
        self.assertEqual(attempts[0]["reason"], REASON_DEPTH_GAP)
        self.assertIn("return_distance_m:", summary.text())
        self.assertIn("return_distance_m: \n", summary.text())

    def test_blank_frame_reattaches_and_keeps_metric_scale(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            blank = np.zeros((COLOR.height, COLOR.width), np.uint8)
            _write_frames(root, [_scene(), blank, _scene(12)])
            summary = run(root, root / "out", command="test")
            with (root / "out" / "trajectory.csv").open(newline="") as handle:
                trajectory = list(csv.DictReader(handle))
            with (root / "out" / "attempts.csv").open(newline="") as handle:
                attempts = list(csv.DictReader(handle))
            visual = _direct_translation(root, 0, 2)
        self.assertEqual(summary.status, "complete")
        assert summary.distance_m is not None
        expected = 12.0 / COLOR.fx
        self.assertAlmostEqual(summary.distance_m, expected, delta=0.01)
        self.assertEqual(trajectory[-1]["frame"], "2")
        self.assertEqual(trajectory[-1]["source_frame"], "0")
        self.assertAlmostEqual(float(trajectory[-1]["world_y_m"]), expected, delta=0.01)
        self.assertEqual(attempts[0]["success"], "failure")
        self.assertEqual(attempts[1]["source_frame"], "0")
        self.assertEqual(attempts[1]["success"], "success")
        self.assertAlmostEqual(float(visual[0]), expected, delta=0.01)

    def test_prefix_is_a_smoke_run(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write_frames(root, [_scene(), _scene()])
            summary = run(root, root / "out", frame_limit=1, command="test")
        self.assertEqual(summary.status, "sample")
        self.assertEqual(summary.method, "orb")
        self.assertIn("method: orb", summary.text())
        self.assertIsNone(summary.distance_m)
        self.assertFalse(summary.connected)

    def test_sift_is_selected_and_the_default_cli_stays_orb(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write_frames(root, [_scene(), _scene(12)])
            with patch(
                "channels.rgbd.trajectory.odometry.match_method", wraps=match_method
            ) as wrapped:
                summary = run(root, root / "sift", method="sift", command="sift-test")
            self.assertEqual(summary.method, "sift")
            self.assertIn("method: sift", summary.text())
            self.assertEqual([call.args[0] for call in wrapped.call_args_list], ["sift"])
            assert summary.distance_m is not None
            self.assertAlmostEqual(summary.distance_m, 12.0 / COLOR.fx, delta=0.015)
            self.assertEqual(
                main(["--dataset", str(root), "--out", str(root / "default"), "--frames", "1"]),
                0,
            )
            default_text = (root / "default" / "summary.txt").read_text()
            self.assertIn("method: orb", default_text)
            self.assertIn("--method orb", default_text)
            self.assertEqual(
                main(
                    [
                        "--dataset",
                        str(root),
                        "--out",
                        str(root / "cli-sift"),
                        "--frames",
                        "2",
                        "--method",
                        "sift",
                    ]
                ),
                0,
            )
            sift_text = (root / "cli-sift" / "summary.txt").read_text()
            self.assertIn("method: sift", sift_text)
            self.assertIn("--method sift", sift_text)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write_frames(root, [_scene()])
            with self.assertRaises(FeatureError):
                run(root, root / "out", method="hog")

    def test_off_stays_on_the_existing_pose_path(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write_frames(root, [_scene(), _scene(12)])
            posed_patch = patch(
                "channels.rgbd.trajectory.odometry.estimate_feature_pose",
                wraps=estimate_feature_pose,
            )
            scored_patch = patch("channels.rgbd.trajectory.odometry.score_match_pairs")
            with posed_patch as posed, scored_patch as scored:
                summary = run(root, root / "out", method="sift", command="off")
        self.assertEqual(summary.reliability, "off")
        self.assertIn("selection: off", summary.text())
        self.assertNotIn(SELECTION_LABEL, summary.text())
        self.assertGreaterEqual(posed.call_count, 1)
        scored.assert_not_called()
        assert summary.distance_m is not None
        self.assertAlmostEqual(summary.distance_m, 12.0 / COLOR.fx, delta=0.015)

    def test_filters_share_a_count_and_bridges_use_the_attempt_interval(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            blank = np.zeros((COLOR.height, COLOR.width), np.uint8)
            _write_frames(root, [_scene(), blank, _scene(12)])
            _write_imu(root)
            intervals: list[tuple[int, int]] = []

            def spy(
                gyro: object,
                accel: object,
                start_ns: int,
                end_ns: int,
            ) -> PredictedMotion:
                intervals.append((start_ns, end_ns))
                return PredictedMotion(np.eye(3), np.zeros(3))

            with patch("channels.rgbd.trajectory.odometry.color_motion", side_effect=spy):
                residual = run(root, root / "residual", method="sift", reliability="residual")
                spatial = run(root, root / "spatial", method="sift", reliability="spatial")
            with (root / "residual" / "attempts.csv").open(newline="") as handle:
                attempts = list(csv.DictReader(handle))
        self.assertIn((0, 66_000_000), intervals)
        self.assertNotIn((33_000_000, 66_000_000), intervals)
        success = next(row for row in attempts if row["success"] == "success")
        self.assertEqual(success["source_frame"], "0")
        self.assertEqual(success["target_frame"], "2")
        self.assertEqual(residual.scorable_matches, spatial.scorable_matches)
        self.assertEqual(residual.kept_scored_matches, spatial.kept_scored_matches)
        self.assertGreater(residual.scorable_matches, 0)
        self.assertEqual(
            residual.scorable_matches - residual.kept_scored_matches,
            spatial.scorable_matches - spatial.kept_scored_matches,
        )
        self.assertIn(SELECTION_LABEL, residual.text())
        self.assertIn("selection: residual", residual.text())
        self.assertIn("selection: spatial", spatial.text())

    def test_color_motion_uses_the_camera_lever_arm(self) -> None:
        seen: list[tuple[int, int]] = []

        class _Fake:
            def estimate(
                self,
                gyro: object,
                accel: object,
                start_ns: int,
                end_ns: int,
            ) -> dict[str, object]:
                seen.append((start_ns, end_ns))
                return {"r10": np.eye(3).tolist(), "t10": [0.2, 0.0, 0.0]}

        def reading(stamp: int, accel_z: float) -> dict[str, object]:
            return {
                "timestamp_ns": stamp,
                "angular_velocity": (0.0, 0.0, 0.0),
                "linear_acceleration": (0.0, 0.0, accel_z),
            }

        covered = (reading(0, 0.0), reading(20, 9.8), reading(50, 9.8))
        with patch("channels.rgbd.reliability.motion.imu_motion_method", return_value=_Fake()):
            motion = color_motion(covered, covered, 10, 40)
            missing = color_motion(covered, covered, 40, 40)
            early = color_motion(covered, covered, -30, -10)
        assert motion is not None
        _rotation, translation = motion_imu_to_color(np.eye(3), np.array([0.2, 0.0, 0.0]))
        np.testing.assert_allclose(motion.translation, translation)
        self.assertEqual(seen, [(10, 40)])
        self.assertIsNone(missing)
        self.assertIsNone(early)

    def test_cli_defaults_to_off_and_can_select_spatial(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write_frames(root, [_scene(), _scene()])
            self.assertEqual(
                main(["--dataset", str(root), "--out", str(root / "off"), "--frames", "2"]),
                0,
            )
            off_text = (root / "off" / "summary.txt").read_text()
            self.assertIn("selection: off", off_text)
            self.assertIn("--reliability off", off_text)
            self.assertIn("--method orb", off_text)
            _write_imu(root)
            self.assertEqual(
                main(
                    [
                        "--dataset",
                        str(root),
                        "--out",
                        str(root / "spatial"),
                        "--frames",
                        "2",
                        "--method",
                        "sift",
                        "--reliability",
                        "spatial",
                    ]
                ),
                0,
            )
            spatial_text = (root / "spatial" / "summary.txt").read_text()
            self.assertIn("selection: spatial", spatial_text)
            self.assertIn(SELECTION_LABEL, spatial_text)
            self.assertIn("--reliability spatial", spatial_text)
            self.assertNotIn("--seed", spatial_text)
            for seed in (11, 22):
                self.assertEqual(
                    main(
                        [
                            "--dataset",
                            str(root),
                            "--out",
                            str(root / f"random-{seed}"),
                            "--frames",
                            "2",
                            "--method",
                            "sift",
                            "--reliability",
                            "random",
                            "--seed",
                            str(seed),
                        ]
                    ),
                    0,
                )
            random_text = (root / "random-11" / "summary.txt").read_text()
            self.assertIn("random_seed: 11", random_text)
            self.assertIn("--seed 11", random_text)
            with (root / "spatial" / "attempts.csv").open(newline="") as handle:
                spatial_attempts = list(csv.DictReader(handle))
            with (root / "random-11" / "attempts.csv").open(newline="") as handle:
                random_attempts = list(csv.DictReader(handle))
            self.assertEqual(
                [row["kept_scored"] for row in spatial_attempts],
                [row["kept_scored"] for row in random_attempts],
            )
            self.assertEqual(
                [row["scorable"] for row in spatial_attempts],
                [row["scorable"] for row in random_attempts],
            )


def _write_imu(folder: Path) -> None:
    gyro = folder / "gyro.csv"
    accel = folder / "accel.csv"
    gyro.write_text(
        "global_timestamp_ns,angular_velocity_x,angular_velocity_y,angular_velocity_z\n"
        "0,0,0,0\n"
        "100000000,0,0,0\n"
    )
    accel.write_text(
        "global_timestamp_ns,linear_acceleration_x,linear_acceleration_y,linear_acceleration_z\n"
        "0,0,0,9.8\n"
        "100000000,0,0,9.8\n"
    )


if __name__ == "__main__":
    unittest.main()
