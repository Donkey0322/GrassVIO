# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportPrivateUsage=false
"""Regressions for content-bound motion caches, gap-aware plots, and repair smoke."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import METHOD_NAMES
from extract.frames import read_frames
from extract.repo import repo_root
from tests.scripts.analysis.test_source_wiring import (
    _frames,
    _pose_row,
    _read_rows,
    _write_rows,
)

_motion = __import__(
    "scripts.analysis.visual_inertial.motion_comparison",
    fromlist=["estimate_visual"],
)
_prior = __import__(
    "scripts.analysis.rgbd.reliability.prior_robustness",
    fromlist=["_pose_matrix"],
)


def _slice(dataset: Path, count: int = 3) -> Path:
    source = repo_root() / "out" / "extract" / "20261106_085224"
    dataset.mkdir()
    names = [f"{index:06d}.png" for index in range(count)]
    for kind in ("rgb", "depth"):
        (dataset / kind).mkdir()
        for name in names:
            (dataset / kind / name).symlink_to(source / kind / name)
    for name in ("rgb_timestamps.csv", "depth_timestamps.csv"):
        lines = (source / name).read_text(encoding="utf-8").splitlines()
        (dataset / name).write_text("\n".join(lines[: count + 1]) + "\n", encoding="utf-8")
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    metadata["source"]["path"] = str(dataset.with_suffix(".db3"))
    (dataset / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return dataset


def _replace_symlink(path: Path, image: np.ndarray) -> None:
    path.unlink()
    if image.ndim == 2:
        cv2.imwrite(str(path), image)
    else:
        cv2.imwrite(str(path), image)


class MotionContentCacheTests(unittest.TestCase):
    def test_replaced_rgb_and_depth_force_a_new_pose(self) -> None:
        calls: list[int] = []
        original = _motion.adjacent_pose

        def wrapped(*args: object, **kwargs: object) -> object:
            calls.append(1)
            return original(*args, **kwargs)

        _motion.adjacent_pose = wrapped
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dataset = _slice(Path(tmp) / "dataset")
                destination = Path(tmp) / "out"
                _motion.estimate_visual(dataset, destination, "sift", 0)
                first = len(calls)
                self.assertGreater(first, 0)
                again = _motion.estimate_visual(dataset, destination, "sift", 0)
                self.assertEqual(len(calls), first)
                manifest = json.loads(again.with_suffix(".manifest.json").read_text())
                self.assertEqual(manifest["schema_version"], 2)
                self.assertIn("input_fingerprint", manifest)
                rgb = dataset / "rgb" / "000001.png"
                sample = cv2.imread(str(rgb), cv2.IMREAD_COLOR)
                assert sample is not None
                _replace_symlink(rgb, np.zeros_like(sample))
                frames = read_frames(dataset / "rgb_timestamps.csv")
                self.assertFalse(
                    _motion.__dict__["_manifest_current"](
                        again.with_suffix(".manifest.json"),
                        dataset,
                        "sift",
                        0,
                        frames,
                        _motion.input_fingerprint(dataset, frames),
                    )
                )
                _motion.estimate_visual(dataset, destination, "sift", 0)
                self.assertGreater(len(calls), first)
                updated = json.loads(again.with_suffix(".manifest.json").read_text())
                self.assertNotEqual(updated["input_fingerprint"], manifest["input_fingerprint"])
                depth_files = [
                    dataset / item["relative_path"]
                    for item in updated["input_fingerprint"]["files"]
                    if item["role"] == "depth"
                ]
                self.assertTrue(depth_files)
                depth = depth_files[0]
                current = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED)
                assert current is not None
                before = len(calls)
                if depth.is_symlink():
                    depth.unlink()
                cv2.imwrite(str(depth), np.zeros_like(current))
                _motion.estimate_visual(dataset, destination, "sift", 0)
                self.assertGreater(len(calls), before)
        finally:
            _motion.adjacent_pose = original

    def test_metadata_change_is_not_reused_and_old_manifests_stay_unverified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = _slice(Path(tmp) / "dataset", count=2)
            destination = Path(tmp) / "out"
            path = _motion.estimate_visual(dataset, destination, "sift", 0)
            frames = read_frames(dataset / "rgb_timestamps.csv")
            manifest_path = path.with_suffix(".manifest.json")
            document = json.loads(manifest_path.read_text(encoding="utf-8"))
            document.pop("input_fingerprint", None)
            document.pop("schema_version", None)
            manifest_path.write_text(json.dumps(document), encoding="utf-8")
            self.assertFalse(
                _motion.__dict__["_manifest_current"](
                    manifest_path,
                    dataset,
                    "sift",
                    0,
                    frames,
                    _motion.input_fingerprint(dataset, frames),
                )
            )
            metadata = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
            metadata["depth_units"] = 0.002
            (dataset / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            calls: list[int] = []
            original = _motion.adjacent_pose

            def wrapped(*args: object, **kwargs: object) -> object:
                calls.append(1)
                return original(*args, **kwargs)

            _motion.adjacent_pose = wrapped
            try:
                _motion.estimate_visual(dataset, destination, "sift", 0)
            finally:
                _motion.adjacent_pose = original
            self.assertGreater(len(calls), 0)
            rows = [
                _pose_row(
                    int(frames[0].index),
                    int(frames[1].index),
                    int(frames[0].global_timestamp_ns),
                    int(frames[1].global_timestamp_ns),
                    "old",
                )
            ]
            _write_rows(destination / "visual_orb.csv", rows)
            with self.assertRaises(FeatureError) as raised:
                _motion.estimate_visual(dataset, destination, "orb", 0)
            self.assertIn("manifest", str(raised.exception).lower())


class MotionGapPlotTests(unittest.TestCase):
    def test_failed_rows_leave_gaps_and_keep_zero(self) -> None:
        frames = _frames(4, 5, 6)
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            rows = [
                _pose_row(4, 5, frames[0].global_timestamp_ns, frames[1].global_timestamp_ns, "0"),
                _pose_row(5, 6, frames[1].global_timestamp_ns, frames[2].global_timestamp_ns, "3"),
            ]
            failed = dict(rows[1])
            failed["status"] = "failed"
            failed["rotation_deg"] = ""
            failed["translation_mm"] = ""
            hog = [rows[0], failed]
            for method in METHOD_NAMES:
                _write_rows(destination / f"visual_{method}.csv", rows if method != "hog" else hog)
            imu = [dict(row) for row in rows]
            imu[0]["status"] = "unavailable"
            imu[0]["rotation_deg"] = ""
            imu[0]["translation_mm"] = ""
            _write_rows(destination / "imu_zero_v0.csv", imu)
            _write_rows(destination / "imu_rgbd_fit.csv", rows)
            self._timestamps(destination, frames)
            _motion.run(
                destination, destination, stage="plot", seed=0, jobs=1, reuse_historical=True
            )
            figure = cv2.imread(str(destination / "comparison_motion.png"))
            self.assertIsNotNone(figure)
            assert figure is not None
            self.assertGreater(int(figure.shape[0]), 200)
            values = _motion.__dict__["_numeric_column"](
                _read_rows(destination / "comparison_zero_v0.csv"),
                "visual_rotation_deg",
            )
            hog_values = [
                values[index]
                for index, row in enumerate(_read_rows(destination / "comparison_zero_v0.csv"))
                if row["method"] == "hog"
            ]
            self.assertEqual(hog_values[0], 0.0)
            self.assertTrue(np.isnan(hog_values[1]))
            acceptance = json.loads(
                (destination / "comparison_acceptance.json").read_text(encoding="utf-8")
            )
            self.assertFalse(acceptance["content_verified"])

    def test_corrupt_number_names_the_field_and_missing_tables_name_the_stage(self) -> None:
        frames = _frames(1, 2)
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            row = _pose_row(1, 2, frames[0].global_timestamp_ns, frames[1].global_timestamp_ns, "1")
            row["rotation_deg"] = "bad"
            for method in METHOD_NAMES:
                _write_rows(destination / f"visual_{method}.csv", [row])
            _write_rows(destination / "imu_zero_v0.csv", [row])
            _write_rows(destination / "imu_rgbd_fit.csv", [row])
            self._timestamps(destination, frames)
            with self.assertRaises(FeatureError) as raised:
                _motion.run(
                    destination, destination, stage="plot", seed=0, jobs=1, reuse_historical=True
                )
            self.assertIn("visual_rotation_deg", str(raised.exception))
            (destination / "visual_hog.csv").unlink()
            with self.assertRaises(FeatureError) as missing:
                _motion.run(
                    destination, destination, stage="plot", seed=0, jobs=1, reuse_historical=True
                )
            self.assertIn("visual_hog.csv", str(missing.exception))
            self.assertIn("visual", str(missing.exception))

    def _timestamps(self, dataset: Path, frames: list[SimpleNamespace]) -> None:
        header = (
            "index,filename,timestamp_ns,header_stamp_ns,global_timestamp,"
            "global_timestamp_ns,system_time,frame_number,metadata\n"
        )
        body = "".join(
            f"{frame.index},{frame.index:06d}.png,1,1,1,{frame.global_timestamp_ns},1,{frame.index},meta\n"
            for frame in frames
        )
        (dataset / "rgb_timestamps.csv").write_text(header + body, encoding="utf-8")


class FixedSourceEvalTests(unittest.TestCase):
    def test_short_sequence_renders_matches_and_solves_both_sets(self) -> None:
        from scripts.analysis.rgbd.reliability.fixed_source_eval import evaluate_fixed_source

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "eval"
            path = evaluate_fixed_source(
                recording="20261106_085224", frame=20, destination=destination, frames=3
            )
            rows = _read_rows(path)
            self.assertEqual({row["set"] for row in rows}, {"unfiltered", "sobol-0074"})
            unfiltered = next(row for row in rows if row["set"] == "unfiltered")
            filtered = next(row for row in rows if row["set"] == "sobol-0074")
            self.assertEqual(unfiltered["recording"], "20261106_085224")
            self.assertEqual(unfiltered["source_frame"], "20")
            self.assertNotEqual(unfiltered["sha256"], "")
            self.assertEqual(unfiltered["pose_ok"], "True")
            self.assertLessEqual(int(filtered["kept"]), int(unfiltered["matches"]))
            self.assertGreaterEqual(int(filtered["kept"]), 6)
            self.assertTrue(
                (destination / "sequence" / "cache" / "matches" / "pair_0000.npz").is_file()
            )
            document = json.loads((destination / "fixed_policy_inputs.json").read_text())
            self.assertFalse(document["weights_searched"])


class RepairSmokeSourceTests(unittest.TestCase):
    def test_a_single_new_source_becomes_the_smoke_recording(self) -> None:
        resolve = _prior.__dict__.get("_resolve_smoke_recording")
        self.assertIsNotNone(resolve)
        assert resolve is not None
        profile = {"smoke_recording": "20260926_102608b"}
        sources = [{"recording": "20261106_085224", "frame": 20, "sha256": "abc"}]
        self.assertEqual(resolve(profile, sources, None), "20261106_085224")

    def test_smoke_dispatch_uses_the_selected_source_identity(self) -> None:
        dispatch = _prior.__dict__.get("_dispatch_smoke")
        self.assertIsNotNone(dispatch)
        assert dispatch is not None
        captured: list[dict[str, object]] = []

        def fake_map(_jobs: int, tasks: list[dict[str, object]]) -> None:
            captured.extend(tasks)

        original = _prior.__dict__["_map"]
        _prior.__dict__["_map"] = fake_map
        try:
            config = {
                "field_seed": 11,
                "link_px": 2.0,
                "margin_px": 1.0,
                "solver_seed": 0,
                "correct_px": 1.0,
                "min_valid_points": 20,
                "min_grid_cells": 6,
                "execution_sources": {
                    "20261106_085224": {"frame": 20, "sha256": "abc123", "bind": True}
                },
            }
            loop = {"border_px": 8, "dynamic_motion_px": 0.5, "correspondence_sensitivity_px": 3.0}
            dispatch(
                SimpleNamespace(jobs=1, force=False),
                config,
                loop,
                "schedule",
                Path("stage"),
                Path("run"),
                {"20261106_085224": "sequence"},
                [{"name": "primary", "priors": [0.0]}],
                [{"name": "unfiltered"}],
                {
                    "smoke_recording": "20261106_085224",
                    "smoke_frame_limit": 3,
                },
            )
        finally:
            _prior.__dict__["_map"] = original
        self.assertTrue(captured)
        self.assertEqual(captured[0]["recording"], "20261106_085224")
        self.assertEqual(captured[0]["source_frame"], 20)
        self.assertEqual(captured[0]["source_sha256"], "abc123")
        self.assertNotIn("20260926_102608b", {task["recording"] for task in captured})

    def test_multiple_sources_require_an_explicit_or_historical_choice(self) -> None:
        resolve = _prior.__dict__["_resolve_smoke_recording"]
        profile = {"smoke_recording": "20260926_102608b"}
        sources = [
            {"recording": "20261106_085224"},
            {"recording": "20260926_155419"},
        ]
        with self.assertRaises(FeatureError):
            resolve(profile, sources, None)
        self.assertEqual(resolve(profile, sources, "20261106_085224"), "20261106_085224")
        with self.assertRaises(FeatureError):
            resolve(profile, sources, "missing")
        both = sources + [{"recording": "20260926_102608b"}]
        self.assertEqual(resolve(profile, both, None), "20260926_102608b")
