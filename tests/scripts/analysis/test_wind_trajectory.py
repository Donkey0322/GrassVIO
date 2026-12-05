# Tests call helpers that the production module keeps private.
# pyright: reportPrivateUsage=false
"""Moving-camera wind clips keep a rotation comparison when velocity is unknown."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.imu.types import ImuReading
from channels.rgbd.trajectory.drawing import _equal_aspect, _mappers
from extract.repo import repo_root
from scripts.analysis.visual_inertial.wind_trajectory import (
    ClipSpec,
    TakeSpec,
    check_clip,
    discover_clips,
    discover_takes,
    imu_position_series,
    position_initialization,
    read_segments,
    reference_policy,
    run,
    write_condition_plots,
)
from tests.world_frame_fixture import write_world_frame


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
    write_world_frame(folder, 0, stamps[0])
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
        labels = repo_root() / "data" / "recording_labels" / "segments.csv"
        rows = read_segments(labels)
        for clip in discover_clips(rows):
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
        from scripts.analysis.visual_inertial.wind_trajectory import SegmentRow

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
        self.assertTrue(all(row["world_x_m"] == "unavailable" for row in imu_rows))
        visual = [row for row in trajectory if row["mode"] == "off"]
        self.assertTrue(all(row["world_x_m"] != "unavailable" for row in visual))
        self.assertIn("Uncalibrated", notes)
        self.assertIn("unavailable", notes)
        self.assertIn("basic", notes)

    def test_stationary_start_still_reports_translation(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene = _scene()
            _write_recording(root, [0, 1_000_000_000, 1_033_000_000], [scene, scene, scene])
            _imu(root, _samples(-20_000_000, 1_050_000_000, 10_000_000))
            write_world_frame(root, 1, 1_000_000_000)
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
        self.assertEqual(series.name, "IMU position estimate")
        self.assertEqual(series.positions.shape, (2, 3))


class PositionOverlayTests(unittest.TestCase):
    def test_current_recordings_have_no_defensible_initial_velocity(self) -> None:
        labels = repo_root() / "data" / "recording_labels" / "segments.csv"
        rows = read_segments(labels)
        first_rgb = 1_000_000_000
        gyro = [
            ImuReading(
                timestamp_ns=first_rgb + 30_000_000,
                angular_velocity=(0.0, 0.0, 0.0),
                linear_acceleration=(0.0, 0.0, 0.0),
            ),
            ImuReading(
                timestamp_ns=first_rgb + 35_000_000,
                angular_velocity=(0.0, 0.0, 0.0),
                linear_acceleration=(0.0, 0.0, 0.0),
            ),
        ]
        starts = (
            ("20261026_172644", 0),
            ("20261030_174818", 0),
            ("20261030_174702", 0),
            ("20261106_085224", 0),
            ("20261106_085301", 123),
            ("20261106_085301", 230),
        )
        for recording, start in starts:
            available, reason = position_initialization(rows, recording, start, gyro, first_rgb)
            self.assertFalse(available, recording)
            self.assertTrue(reason.startswith("position_overlay_available = false"))
            self.assertIn("No gyroscope sample exists before the first RGB frame", reason)
            self.assertIn("not used to initialize an IMU position", reason)
            self.assertIn("camera_motion=moving", reason)
        walking = position_initialization(rows, "20261106_085301", 185, gyro, first_rgb)[1]
        self.assertIn("0-57", walking)
        self.assertIn("zero velocity", walking)

    def test_missing_initialization_writes_no_overlay_and_no_zero_line(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            take = TakeSpec(
                "rec",
                (
                    ClipSpec("rec", 0, 1, "main", "stable", "no_visible_wind"),
                    ClipSpec("rec", 2, 3, "main", "stable", "visible_wind"),
                ),
            )
            _trajectory_csv(root / "trajectory.csv", imu_position=None)
            stale = root / "trajectory_comparison.svg"
            stale.write_text("<svg>IMU position estimate 0,0,0</svg>", encoding="utf-8")
            drew = write_condition_plots(root, take, overlay_available=False)
            portions = (root / "trajectory_portions.svg").read_text(encoding="utf-8")
            orientation = (root / "orientation.svg").read_text(encoding="utf-8")
        self.assertFalse(drew)
        self.assertFalse(stale.is_file())
        self.assertIn("RGB-D VO — No visible wind", portions)
        self.assertIn("RGB-D VO — Visible wind", portions)
        self.assertNotIn("IMU position estimate", portions)
        self.assertNotIn('stroke="#334155" stroke-width="2.5"', portions)
        self.assertIn("rotation from start", orientation)
        self.assertNotIn("IMU position estimate", orientation)

    def test_supported_initialization_overlays_without_resetting_the_boundary(self) -> None:
        from scripts.analysis.visual_inertial.wind_trajectory import SegmentRow

        rows = [
            SegmentRow(
                "rec", 0, 4, "stationary", "tripod_still", "no_visible_wind", "stable", "reviewed"
            ),
            SegmentRow(
                "rec", 5, 8, "moving", "handheld_walk", "visible_wind", "stable", "reviewed"
            ),
        ]
        available, reason = position_initialization(rows, "rec", 5, None, None)
        self.assertTrue(available)
        self.assertTrue(reason.startswith("position_overlay_available = true"))
        self.assertIn("No transform or scale", reason)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            take = TakeSpec(
                "rec",
                (
                    ClipSpec("rec", 0, 1, "main", "stable", "no_visible_wind"),
                    ClipSpec("rec", 2, 3, "main", "stable", "visible_wind"),
                ),
            )
            centers = {
                0: (0.0, 0.0, 0.0),
                1: (0.4, 0.1, 0.2),
                2: (0.9, 0.2, 0.5),
                3: (1.2, 0.3, 0.8),
            }
            imu = {
                0: (0.0, 0.0, 0.0),
                1: (0.2, 0.0, 0.1),
                2: (0.5, 0.05, 0.3),
                3: (0.7, 0.08, 0.4),
            }
            _trajectory_csv(root / "trajectory.csv", imu_position=imu, visual=centers)
            drew = write_condition_plots(root, take, overlay_available=True)
            text = (root / "trajectory_comparison.svg").read_text(encoding="utf-8")
        self.assertTrue(drew)
        self.assertIn("IMU position estimate", text)
        self.assertIn("RGB-D VO — No visible wind", text)
        self.assertIn("RGB-D VO — Visible wind", text)
        calm, wind, imu_lines = _colored_lines(text)
        self.assertEqual(calm[-1], wind[0])
        self.assertNotEqual(wind[0], calm[0])
        expected = _panel_points(
            [imu[0], imu[1], imu[2], imu[3]],
            [centers[0], centers[1], centers[2], centers[3]],
            0,
            1,
        )
        self.assertEqual(imu_lines, expected)


class DiscoveryTests(unittest.TestCase):
    def test_current_labels_keep_the_reviewed_walks(self) -> None:
        labels = repo_root() / "data" / "recording_labels" / "segments.csv"
        takes = discover_takes(read_segments(labels))
        described = [
            (
                take.recording,
                take.start_frame,
                take.end_frame,
                take.clips[0].lighting,
                take.role,
            )
            for take in takes
        ]
        self.assertIn(("20261106_085224", 0, 209, "stable", "combined"), described)
        self.assertIn(("20261106_085224", 470, 523, "uncertain", "per_condition"), described)
        self.assertIn(("20261106_085301", 123, 229, "stable", "combined"), described)
        self.assertIn(("20261106_085301", 230, 431, "uncertain", "combined"), described)
        stable = next(
            take for take in takes if take.recording == "20261106_085224" and take.start_frame == 0
        )
        self.assertEqual(
            [(clip.start_frame, clip.end_frame, clip.wind) for clip in stable.clips],
            [(0, 94, "no_visible_wind"), (95, 209, "visible_wind")],
        )

    def test_a_new_segment_changes_the_chain(self) -> None:
        from scripts.analysis.visual_inertial.wind_trajectory import SegmentRow

        rows = [
            SegmentRow(
                "fresh", 0, 4, "moving", "handheld_walk", "no_visible_wind", "stable", "reviewed"
            ),
            SegmentRow(
                "fresh", 5, 9, "moving", "handheld_walk", "visible_wind", "stable", "reviewed"
            ),
            SegmentRow(
                "fresh", 20, 24, "moving", "handheld_walk", "visible_wind", "uncertain", "reviewed"
            ),
            SegmentRow(
                "fresh", 10, 12, "moving", "handheld_slow", "visible_wind", "stable", "reviewed"
            ),
        ]
        takes = discover_takes(rows)
        self.assertEqual(
            [(take.start_frame, take.end_frame, take.role) for take in takes],
            [(0, 9, "combined"), (20, 24, "per_condition")],
        )


def _identity() -> dict[str, str]:
    return {
        "r00": "1",
        "r01": "0",
        "r02": "0",
        "r10": "0",
        "r11": "1",
        "r12": "0",
        "r20": "0",
        "r21": "0",
        "r22": "1",
    }


def _trajectory_csv(
    path: Path,
    imu_position: dict[int, tuple[float, float, float]] | None,
    visual: dict[int, tuple[float, float, float]] | None = None,
) -> None:
    if visual is None:
        visual = {0: (0.0, 0.0, 0.0), 1: (0.2, 0.0, 0.1), 2: (0.5, 0.1, 0.2), 3: (0.7, 0.1, 0.4)}
    fields = [
        "mode",
        "frame",
        "timestamp_ns",
        "x_m",
        "y_m",
        "z_m",
        "r00",
        "r01",
        "r02",
        "r10",
        "r11",
        "r12",
        "r20",
        "r21",
        "r22",
        "imu_position_difference_m",
        "imu_rotation_difference_deg",
    ]
    rows: list[dict[str, str]] = []
    for frame, center in visual.items():
        row = {
            "mode": "off",
            "frame": str(frame),
            "timestamp_ns": str(frame * 33_000_000),
            "x_m": str(center[0]),
            "y_m": str(center[1]),
            "z_m": str(center[2]),
            **_identity(),
            "imu_position_difference_m": "",
            "imu_rotation_difference_deg": "0",
        }
        rows.append(row)
        imu_center = None if imu_position is None else imu_position[frame]
        imu_row = {
            "mode": "imu",
            "frame": str(frame),
            "timestamp_ns": str(frame * 33_000_000),
            "x_m": "unavailable" if imu_center is None else str(imu_center[0]),
            "y_m": "unavailable" if imu_center is None else str(imu_center[1]),
            "z_m": "unavailable" if imu_center is None else str(imu_center[2]),
            **_identity(),
            "imu_position_difference_m": "unavailable",
            "imu_rotation_difference_deg": "0",
        }
        rows.append(imu_row)
    write_world_frame(path.parent, 0, 0)
    for row in rows:
        row["coordinate_frame"] = "grassvio-world-frame-v1"
        for axis in "xyz":
            row[f"world_{axis}_m"] = row.pop(f"{axis}_m")
    fields = [f"world_{key}" if key in ("x_m", "y_m", "z_m") else key for key in fields]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fields, "coordinate_frame"])
        writer.writeheader()
        writer.writerows(rows)


def _colored_lines(text: str) -> tuple[list[str], list[str], list[str]]:
    import re

    found: dict[str, list[tuple[str, str]]] = {"#0f766e": [], "#c2410c": [], "#334155": []}
    pattern = re.compile(
        r'x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)" '
        r'stroke="([^"]+)" stroke-width="2.5"'
    )
    for match in pattern.finditer(text):
        color = match.group(5)
        if color not in found or len(found[color]) >= 3:
            continue
        found[color].append(
            (f"{match.group(1)},{match.group(2)}", f"{match.group(3)},{match.group(4)}")
        )
    calm = [found["#0f766e"][0][0], *[item[1] for item in found["#0f766e"][:2]]]
    wind = [found["#c2410c"][0][0], found["#c2410c"][0][1]]
    imu = [found["#334155"][0][0], *[item[1] for item in found["#334155"][:3]]]
    return calm, wind, imu


def _panel_points(
    imu: list[tuple[float, float, float]],
    visual: list[tuple[float, float, float]],
    x_axis: int,
    y_axis: int,
) -> list[str]:
    xs = [point[x_axis] for point in (*imu, *visual)]
    ys = [point[y_axis] for point in (*imu, *visual)]
    x_low, x_high, y_low, y_high = _equal_aspect(
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        480,
        460,
    )
    sx, sy = _mappers(80, 56, 480, 460, x_low, x_high, y_low, y_high)
    return [f"{sx(point[x_axis]):.1f},{sy(point[y_axis]):.1f}" for point in imu]


if __name__ == "__main__":
    unittest.main()
