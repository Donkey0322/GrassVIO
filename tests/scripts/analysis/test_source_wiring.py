# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false
"""Regression tests for source, cache, repair-parent, and gravity-frame wiring."""

from __future__ import annotations

import csv
import hashlib
import importlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.geometry import euler_rotation
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.method.registry import METHOD_NAMES
from channels.rgbd.method.types import MatchPair
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.source_selection import (
    apply_source_override,
    cache_identity,
)

_joint = importlib.import_module("scripts.analysis.rgbd.reliability.joint_search")
_prior = importlib.import_module("scripts.analysis.rgbd.reliability.prior_robustness")
_motion = importlib.import_module("scripts.analysis.visual_inertial.motion_comparison")
_gravity = importlib.import_module("scripts.analysis.visual_inertial.gravity_vectors")

_sources = _joint.__dict__["_sources"]
_prior_sources = _prior.__dict__["_sources"]
_sequence_directory = _joint.__dict__["_sequence_directory"]
_cached_pose = _joint.__dict__["_cached_pose"]
_prior_cached_pose = _prior.__dict__["_cached_pose"]
_repair_policy = _prior.__dict__["_repair_policy"]
_require_repair_parent = _prior.__dict__["_require_repair_parent"]
_visual_matches = _motion.__dict__["_visual_matches"]


def _load(name: str) -> dict[str, Any]:
    path = repo_root() / "data" / "experiments" / name
    return json.loads(path.read_text(encoding="utf-8"))


def _loop() -> dict[str, object]:
    config = _load("reliability_joint_search.json")
    return json.loads((repo_root() / str(config["loop_config"])).read_text(encoding="utf-8"))


def _profile(config: dict[str, object], name: str = "smoke") -> dict[str, object]:
    profiles = config["profiles"]
    assert isinstance(profiles, dict)
    profile = profiles[name]
    assert isinstance(profile, dict)
    return profile


def _matches() -> tuple[MatchPair, ...]:
    rotation = euler_rotation((2.0, -3.0, 5.0))
    translation = np.array([0.04, -0.02, 0.06])
    camera = COLOR.matrix()
    rng = np.random.default_rng(3)
    pairs: list[MatchPair] = []
    for index in range(80):
        u = float(rng.uniform(80, 560))
        v = float(rng.uniform(80, 400))
        point_a = np.linalg.inv(camera) @ np.array([u, v, 1.0])
        point_b = rotation @ point_a + translation
        projected = camera @ point_b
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
    return tuple(pairs)


def _frames(*indexes: int) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(index=index, global_timestamp_ns=1_000_000_000 + index * 33_000_000)
        for index in indexes
    ]


def _pose_row(source: int, target: int, t0: int, t1: int, marker: str) -> dict[str, str]:
    return {
        "pair_index": str(source),
        "target_frame": str(target),
        "t0_ns": str(t0),
        "t1_ns": str(t1),
        "status": "ok",
        "reason": marker,
        "rotation_deg": marker,
        "translation_mm": marker,
    }


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _policy(spatial: float, policy_id: str) -> dict[str, float | str]:
    return {
        "policy_id": policy_id,
        "spatial": spatial,
        "deformation": 0.4,
        "temporal": 3.0,
        "persistence": 0.5,
        "residual": 5.0,
        "threshold": 0.6,
        "retain": 0.9,
        "origin": "test",
    }


class SourceExecutionTests(unittest.TestCase):
    def test_requested_frames_reach_sources_sequence_and_pose_cache(self) -> None:
        config = _load("reliability_joint_search.json")
        loop = _loop()
        overridden, fingerprint = apply_source_override(
            config, recordings=None, sources=["20260926_102608b:21"], demo_recording=None
        )
        args = SimpleNamespace(source_override=fingerprint, simulation_root=None, extract_root=None)
        rows = _sources(args, loop, _profile(overridden), True)
        self.assertEqual([int(row["frame"]) for row in rows], [21])
        self.assertEqual(rows[0]["recording"], "20260926_102608b")
        image = Path(str(rows[0]["path"]))
        self.assertEqual(image.name, "000021.png")
        self.assertEqual(hashlib.sha256(image.read_bytes()).hexdigest(), rows[0]["sha256"])
        depth = cv2.imread(str(rows[0]["depth"]), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(depth)
        assert depth is not None
        self.assertGreater(int(depth.size), 0)
        other, other_fp = apply_source_override(
            config, recordings=None, sources=["20260926_102608b:20"], demo_recording=None
        )
        other_args = SimpleNamespace(
            source_override=other_fp, simulation_root=None, extract_root=None
        )
        frame20 = _sources(other_args, loop, _profile(other), True)[0]
        self.assertNotEqual(Path(str(frame20["path"])).read_bytes(), image.read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            args.simulation_root = Path(tmp)
            other_args.simulation_root = Path(tmp)
            sequence21 = _sequence_directory(loop, overridden, rows[0], args)
            sequence20 = _sequence_directory(loop, other, frame20, other_args)
        self.assertIn("f000021", sequence21)
        self.assertIn("f000020", sequence20)
        self.assertNotEqual(sequence21.rsplit("_", 1)[-1], sequence20.rsplit("_", 1)[-1])
        prior_rows = _prior_sources(args, loop, _profile(overridden), True)
        self.assertEqual(int(prior_rows[0]["frame"]), 21)
        prior_config = _load("reliability_prior_robustness.json")
        prior_config["execution_sources"] = {
            "20260926_102608b": {"frame": 21, "sha256": rows[0]["sha256"], "bind": True}
        }
        self.assertEqual(
            cache_identity(prior_config, "20260926_102608b")["source_sha256"], rows[0]["sha256"]
        )
        task = _prior.__dict__["_common_task"](
            prior_config,
            loop,
            "schedule",
            Path("stage"),
            "20260926_102608b",
            sequence21,
            4,
            SimpleNamespace(jobs=1),
        )
        self.assertEqual(task["source_frame"], 21)
        self.assertEqual(task["source_sha256"], rows[0]["sha256"])
        self.assertTrue(task["bind_source_cache"])
        matches = _matches()
        indexes = np.arange(len(matches), dtype=np.int64)
        depth_mm = np.full((480, 640), 1000, dtype=np.uint16)
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = Path(cache_dir)
            solved = _cached_pose(
                cache,
                "20260926_102608b",
                0,
                matches,
                indexes,
                depth_mm,
                COLOR.matrix(),
                0,
                source_frame=21,
                source_sha256=str(rows[0]["sha256"]),
            )
            other_pose = _cached_pose(
                cache,
                "20260926_102608b",
                0,
                matches,
                indexes,
                depth_mm,
                COLOR.matrix(),
                0,
                source_frame=20,
                source_sha256=str(frame20["sha256"]),
            )
            prior_solved = _prior_cached_pose(
                cache,
                "20260926_102608b",
                0,
                matches,
                indexes,
                depth_mm,
                COLOR.matrix(),
                0,
                source_frame=21,
                source_sha256=str(rows[0]["sha256"]),
            )
            files = list(cache.glob("*.npz"))
        self.assertTrue(solved.ok)
        self.assertTrue(other_pose.ok)
        self.assertTrue(prior_solved.ok)
        self.assertGreaterEqual(len(files), 3)

    def test_recording_outside_the_original_three_is_used(self) -> None:
        config = _load("reliability_joint_search.json")
        loop = _loop()
        overridden, fingerprint = apply_source_override(
            config, recordings=None, sources=["20261106_085224:20"], demo_recording=None
        )
        args = SimpleNamespace(source_override=fingerprint, simulation_root=None, extract_root=None)
        rows = _sources(args, loop, _profile(overridden), True)
        self.assertEqual(
            [(row["recording"], int(row["frame"])) for row in rows], [("20261106_085224", 20)]
        )
        self.assertTrue(Path(str(rows[0]["depth"])).is_file())
        metadata = json.loads(
            Path(str(rows[0]["path"])).parents[1].joinpath("metadata.json").read_text()
        )
        self.assertEqual(Path(metadata["source"]["path"]).stem, "20261106_085224")

    def test_missing_depth_does_not_fall_back_to_an_old_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recording = root / "clip-gamma"
            self._write_extract(recording, frame=3, depth=False)
            digest = hashlib.sha256((recording / "rgb" / "000003.png").read_bytes()).hexdigest()
            args = SimpleNamespace(
                source_override={
                    "mode": "source-frames",
                    "sources": [{"recording": "clip-gamma", "source_frame": 3, "sha256": digest}],
                },
                extract_root=root,
                simulation_root=None,
            )
            profile = {"recordings": ["clip-gamma"]}
            with self.assertRaises(FeatureError) as raised:
                _sources(args, _loop(), profile, True)
        self.assertIn("depth", str(raised.exception).lower())

    def test_dry_run_prints_the_same_sources_as_execution(self) -> None:
        text = self._dry_run(
            _joint, ["--profile", "smoke", "--dry-run", "--source", "20260926_102608b:21"]
        )
        self.assertIn("recording=20260926_102608b", text)
        self.assertIn("frame=21", text)
        other = self._dry_run(
            _prior, ["--profile", "smoke", "--dry-run", "--source", "20261106_085224:20"]
        )
        self.assertIn("recording=20261106_085224", other)
        self.assertIn("frame=20", other)
        self.assertNotIn("frame=21", other)

    def _dry_run(self, module: object, argv: list[str]) -> str:
        buffer = io.StringIO()
        main = module.__dict__["main"]
        with redirect_stdout(buffer):
            code = main(argv)
        self.assertEqual(code, 0, buffer.getvalue())
        return buffer.getvalue()

    def _write_extract(self, recording: Path, frame: int, *, depth: bool) -> None:
        (recording / "rgb").mkdir(parents=True)
        (recording / "depth").mkdir()
        cv2.imwrite(
            str(recording / "rgb" / f"{frame:06d}.png"), np.full((8, 8, 3), frame, np.uint8)
        )
        if depth:
            cv2.imwrite(
                str(recording / "depth" / f"{frame:06d}.png"),
                np.full((8, 8), 1000, np.uint16),
            )
        (recording / "metadata.json").write_text(
            json.dumps({"source": {"path": f"/data/{recording.name}.db3"}}),
            encoding="utf-8",
        )
        row = f"{frame},{frame:06d}.png,10,10,10,10,10,{frame},meta\n"
        header = (
            "index,filename,timestamp_ns,header_stamp_ns,global_timestamp,"
            "global_timestamp_ns,system_time,frame_number,metadata\n"
        )
        (recording / "rgb_timestamps.csv").write_text(header + row, encoding="utf-8")
        (recording / "depth_timestamps.csv").write_text(header + row, encoding="utf-8")


class MotionCacheTests(unittest.TestCase):
    def test_interval_key_rejects_middle_duplicate_gap_and_order(self) -> None:
        short = _frames(0, 1)
        long = _frames(20, 21, 22, 23)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            short_rows = [
                _pose_row(0, 1, short[0].global_timestamp_ns, short[1].global_timestamp_ns, "1")
            ]
            short_rows[0]["target_frame"] = "9"
            short_path = root / "short.csv"
            _write_rows(short_path, short_rows)
            self.assertFalse(_visual_matches(short_path, short))
            rows = [
                _pose_row(20, 21, long[0].global_timestamp_ns, long[1].global_timestamp_ns, "1"),
                _pose_row(21, 22, long[1].global_timestamp_ns, long[2].global_timestamp_ns, "2"),
                _pose_row(22, 23, long[2].global_timestamp_ns, long[3].global_timestamp_ns, "3"),
            ]
            good = root / "good.csv"
            _write_rows(good, rows)
            self.assertTrue(_visual_matches(good, long))
            shifted = [dict(row) for row in rows]
            shifted[1]["t0_ns"] = "1"
            middle = root / "middle.csv"
            _write_rows(middle, shifted)
            self.assertFalse(_visual_matches(middle, long))
            duplicated = [rows[0], dict(rows[0]), rows[2]]
            duplicate = root / "duplicate.csv"
            _write_rows(duplicate, duplicated)
            self.assertFalse(_visual_matches(duplicate, long))
            last = long[2].global_timestamp_ns
            gapped = [rows[0], _pose_row(30, 31, 1, last, "gap")]
            gap = root / "gap.csv"
            _write_rows(gap, gapped)
            self.assertFalse(_visual_matches(gap, long[:3]))
            ordered = root / "order.csv"
            _write_rows(ordered, [rows[0], rows[2], rows[1]])
            self.assertFalse(_visual_matches(ordered, long))

    def test_shuffled_imu_is_not_zipped_onto_visual_rows(self) -> None:
        frames = _frames(4, 5, 6, 7)
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            visual = [
                _pose_row(4, 5, frames[0].global_timestamp_ns, frames[1].global_timestamp_ns, "10"),
                _pose_row(5, 6, frames[1].global_timestamp_ns, frames[2].global_timestamp_ns, "20"),
                _pose_row(6, 7, frames[2].global_timestamp_ns, frames[3].global_timestamp_ns, "30"),
            ]
            imu = [visual[0], visual[2], visual[1]]
            for method in METHOD_NAMES:
                _write_rows(destination / f"visual_{method}.csv", visual)
            _write_rows(destination / "imu_zero_v0.csv", imu)
            _write_rows(destination / "imu_rgbd_fit.csv", imu)
            with self.assertRaises(FeatureError):
                _motion.write_comparison_tables(destination, destination, frames)
            self.assertFalse((destination / "comparison_zero_v0.csv").exists())

    def test_visual_cache_keeps_source_method_and_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._slice(Path(tmp) / "dataset", count=3)
            destination = Path(tmp) / "out"
            from extract.frames import read_frames

            frames = read_frames(dataset / "rgb_timestamps.csv")
            stale = [
                _pose_row(
                    int(left.index),
                    int(right.index),
                    int(left.global_timestamp_ns),
                    int(right.global_timestamp_ns),
                    "ok",
                )
                for left, right in zip(frames[:-1], frames[1:], strict=True)
            ]
            stale[1]["t0_ns"] = "1"
            stale[1]["reason"] = "stale"
            _write_rows(destination / "visual_sift.csv", stale)
            with self.assertRaises(FeatureError) as raised:
                _motion.estimate_visual(dataset, destination, "sift", 0)
            self.assertIn("interval", str(raised.exception).lower())
            (destination / "visual_sift.csv").unlink()
            fresh = _motion.estimate_visual(dataset, destination, "sift", 0)
            manifest = json.loads(fresh.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["solver_seed"], 0)
            self.assertEqual(manifest["method"], "sift")
            self.assertEqual(manifest["recording"], dataset.name)
            self.assertTrue(manifest["intervals"])
            again = _motion.estimate_visual(dataset, destination, "sift", 1)
            reused = _read_rows(again)
            self.assertNotEqual(reused[0]["reason"], "stale")
            self.assertNotEqual(
                json.loads(again.with_suffix(".manifest.json").read_text())["solver_seed"],
                manifest["solver_seed"],
            )

    def test_historical_cache_is_not_silently_verified(self) -> None:
        frames = _frames(0, 1)
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset"
            self._timestamp_only(dataset, frames)
            destination = Path(tmp) / "out"
            rows = [
                _pose_row(0, 1, frames[0].global_timestamp_ns, frames[1].global_timestamp_ns, "old")
            ]
            _write_rows(destination / "visual_sift.csv", rows)
            with self.assertRaises(FeatureError) as raised:
                _motion.estimate_visual(dataset, destination, "sift", 0)
            self.assertIn("manifest", str(raised.exception).lower())
            kept = _motion.estimate_visual(dataset, destination, "sift", 0, reuse_historical=True)
            document = json.loads(kept.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(document["historical_intervals_checked"])
            self.assertFalse(document["solver_settings_verified"])
            self.assertEqual(_read_rows(kept)[0]["reason"], "old")

    def test_plot_stage_writes_a_figure_and_jobs_reaches_the_worker(self) -> None:
        frames = _frames(8, 9, 10)
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            rows = [
                _pose_row(8, 9, frames[0].global_timestamp_ns, frames[1].global_timestamp_ns, "1"),
                _pose_row(9, 10, frames[1].global_timestamp_ns, frames[2].global_timestamp_ns, "2"),
            ]
            for method in METHOD_NAMES:
                _write_rows(destination / f"visual_{method}.csv", rows)
            _write_rows(destination / "imu_zero_v0.csv", rows)
            _write_rows(destination / "imu_rgbd_fit.csv", rows)
            self._timestamp_only(destination, frames)
            _motion.run(
                destination, destination, stage="plot", seed=0, jobs=1, reuse_historical=True
            )
            figure = cv2.imread(str(destination / "comparison_motion.png"))
            self.assertIsNotNone(figure)
            assert figure is not None
            self.assertGreater(int(figure.shape[1]), 50)
            rows[1]["t1_ns"] = "5"
            _write_rows(destination / "visual_sift.csv", rows)
            figure_path = destination / "comparison_motion.png"
            figure_path.unlink()
            with self.assertRaises(FeatureError):
                _motion.run(
                    destination, destination, stage="plot", seed=0, jobs=1, reuse_historical=True
                )
            self.assertFalse(figure_path.exists())
        seen: list[int] = []

        class Pool:
            def __init__(self, max_workers: int) -> None:
                seen.append(max_workers)

            def __enter__(self) -> Pool:
                return self

            def __exit__(self, *_args: object) -> bool:
                return False

            def map(self, function, items):  # type: ignore[no-untyped-def]
                return [function(item) for item in items]

        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._slice(Path(tmp) / "dataset")
            destination = Path(tmp) / "out"
            original = _motion.__dict__["ProcessPoolExecutor"]
            _motion.__dict__["ProcessPoolExecutor"] = Pool
            try:
                _motion.run(dataset, destination, stage="visual", seed=0, jobs=2, methods=("sift",))
            finally:
                _motion.__dict__["ProcessPoolExecutor"] = original
            self.assertEqual(seen, [2])
            self.assertTrue((destination / "visual_sift.csv").is_file())
            self.assertTrue((destination / "visual_sift.manifest.json").is_file())

    def _slice(self, dataset: Path, count: int = 2) -> Path:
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

    def _timestamp_only(self, dataset: Path, frames: list[SimpleNamespace]) -> None:
        dataset.mkdir(parents=True, exist_ok=True)
        header = (
            "index,filename,timestamp_ns,header_stamp_ns,global_timestamp,"
            "global_timestamp_ns,system_time,frame_number,metadata\n"
        )
        body = "".join(
            f"{frame.index},{frame.index:06d}.png,1,1,1,{frame.global_timestamp_ns},1,{frame.index},meta\n"
            for frame in frames
        )
        (dataset / "rgb_timestamps.csv").write_text(header + body, encoding="utf-8")
        (dataset / "metadata.json").write_text(
            json.dumps({"source": {"path": f"/data/{dataset.name}.db3"}}),
            encoding="utf-8",
        )


class RepairParentTests(unittest.TestCase):
    def test_repair_reads_the_requested_parent_rather_than_the_config_fold(self) -> None:
        config = _load("reliability_prior_robustness.json")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent_a = self._parent(root / "a" / "repair", 1.25, "parent-a")
            parent_b = self._parent(root / "b" / "repair", 4.5, "parent-b")
            config["repair_fold"] = str(root / "missing-fold.json")
            config["repair_source"] = str(root / "missing-source")
            _require_repair_parent(parent_a, config)
            policy = _repair_policy(config)
            self.assertAlmostEqual(policy.spatial, 1.25)
            self.assertEqual(config["bound_parent"]["policy_id"], "parent-a")
            _require_repair_parent(parent_b, config)
            self.assertAlmostEqual(_repair_policy(config).spatial, 4.5)
            self.assertEqual(config["bound_parent"]["pose_cache_run"], str(parent_b.parent))
            text_a = self._dry_run(parent_a, "1.250000")
            text_b = self._dry_run(parent_b, "4.500000")
            self.assertNotEqual(
                text_a.partition("schedule=")[2][:12],
                text_b.partition("schedule=")[2][:12],
            )

    def test_same_recording_names_do_not_authorize_a_different_frame(self) -> None:
        config = _load("reliability_prior_robustness.json")
        overridden, fingerprint = apply_source_override(
            config, recordings=None, sources=["20260926_102608b:21"], demo_recording=None
        )
        overridden["source_override"] = fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            parent = self._parent(Path(tmp) / "parent" / "repair", 1.0, "historical-frame")
            decision = json.loads((parent / "decision.json").read_text(encoding="utf-8"))
            decision["sources"] = [
                {"recording": "20260926_102608b", "source_frame": 20, "sha256": "abc"}
            ]
            (parent / "decision.json").write_text(json.dumps(decision), encoding="utf-8")
            with self.assertRaises(FeatureError) as raised:
                _require_repair_parent(parent, overridden)
        self.assertIn("21", str(raised.exception))

    def test_missing_parent_cache_fails_before_repair_output(self) -> None:
        config = _load("reliability_prior_robustness.json")
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "parent" / "repair"
            parent.mkdir(parents=True)
            recordings = config["profiles"]["repair"]["recordings"]
            (parent / "decision.json").write_text(
                json.dumps({"recordings": recordings, "policy": _policy(1.0, "nocache")}),
                encoding="utf-8",
            )
            out = Path(tmp) / "out"
            code = _prior.main(
                [
                    "--profile",
                    "repair",
                    "--dry-run",
                    "--parent-stage",
                    str(parent),
                    "--out",
                    str(out),
                ]
            )
            self.assertEqual(code, 1)
            self.assertFalse(any(out.rglob("repair_inputs.json")))

    def _parent(self, stage: Path, spatial: float, policy_id: str) -> Path:
        stage.mkdir(parents=True)
        config = _load("reliability_prior_robustness.json")
        recordings = config["profiles"]["repair"]["recordings"]
        (stage / "decision.json").write_text(
            json.dumps({"recordings": recordings, "policy": _policy(spatial, policy_id)}),
            encoding="utf-8",
        )
        cache = stage.parent / "pose_cache"
        cache.mkdir()
        np.savez(cache / "dummy.npz", ok=np.int8(1))
        return stage

    def _dry_run(self, parent: Path, spatial: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = _prior.main(
                    [
                        "--profile",
                        "repair",
                        "--dry-run",
                        "--parent-stage",
                        str(parent),
                        "--out",
                        tmp,
                    ]
                )
            text = buffer.getvalue()
            self.assertEqual(code, 0, text)
            self.assertIn(f"spatial={spatial}", text)
            self.assertIn(str(parent), text)
            written = list(Path(tmp).rglob("repair_inputs.json"))
            self.assertEqual(len(written), 1)
            document = json.loads(written[0].read_text(encoding="utf-8"))
            self.assertEqual(document["decision_path"], str(parent / "decision.json"))
            self.assertAlmostEqual(document["policy"]["spatial"], float(spatial))
            return text


class GravityFrameTests(unittest.TestCase):
    def test_requested_frames_keep_the_original_time_origin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset, manifest = self._dataset(Path(tmp), omega=0.2)
            destination = Path(tmp) / "out"
            _gravity.export_gravity_vectors(dataset, manifest, destination, frames=[100, 101, 100])
            rows = _read_rows(destination / "gravity_unit_vectors.csv")
            self.assertEqual([int(row["frame"]) for row in rows], [100, 101])
            vectors = [self._vector(row) for row in rows]
            self.assertFalse(np.allclose(vectors[0], vectors[1]))
            self.assertFalse(np.allclose(vectors[0], np.array([0.0, 0.0, 1.0])))
            self.assertTrue(
                all(row["rest_window"].startswith("0.040000000..0.080000000") for row in rows)
            )
            note = (destination / "gravity_note.md").read_text(encoding="utf-8")
            self.assertNotIn("g_hat_c2", note)
            self.assertNotIn("Rest midpoint to frame 2", note)
            self.assertNotIn("existing frame-2", note)
            anchor_out = Path(tmp) / "anchor"
            _gravity.export_gravity_vectors(dataset, manifest, anchor_out, frames=[2, 100])
            anchor_rows = _read_rows(anchor_out / "gravity_unit_vectors.csv")
            self.assertEqual(anchor_rows[0]["status"], "estimated_from_imu_rest")
            self.assertEqual(anchor_rows[0]["direct_imu_coverage"], "true")
            self.assertEqual(anchor_rows[1]["status"], "transported_from_anchor")

    def test_zero_rate_transport_matches_the_anchor_and_uncovered_frames_stay_blank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset, manifest = self._dataset(Path(tmp), omega=0.0)
            destination = Path(tmp) / "zero"
            _gravity.export_gravity_vectors(dataset, manifest, destination, frames=[100])
            row = _read_rows(destination / "gravity_unit_vectors.csv")[0]
            self.assertEqual(row["status"], "transported_from_anchor")
            self.assertTrue(np.allclose(self._vector(row), np.array([0.0, 0.0, 1.0]), atol=1e-8))
            uncovered, uncovered_manifest = self._dataset(
                Path(tmp) / "late", omega=0.2, gyro_start=5_000_000_000
            )
            blank = Path(tmp) / "blank"
            _gravity.export_gravity_vectors(uncovered, uncovered_manifest, blank, frames=[100, 101])
            rows = _read_rows(blank / "gravity_unit_vectors.csv")
            self.assertEqual([row["status"] for row in rows], ["unavailable", "unavailable"])
            self.assertTrue(all(row["gravity_unit_x"] == "" for row in rows))
            note = (blank / "gravity_note.md").read_text(encoding="utf-8")
            self.assertIn("unavailable", note.lower())
            self.assertIn("100", note)
            self.assertIn("101", note)

    def test_missing_frame_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset, manifest = self._dataset(Path(tmp), omega=0.2)
            destination = Path(tmp) / "missing"
            with self.assertRaises(ValueError):
                _gravity.export_gravity_vectors(dataset, manifest, destination, frames=[999])
            self.assertFalse(destination.exists())

    def _vector(self, row: dict[str, str]) -> np.ndarray:
        return np.array(
            [
                float(row["gravity_unit_x"]),
                float(row["gravity_unit_y"]),
                float(row["gravity_unit_z"]),
            ]
        )

    def _dataset(
        self, root: Path, *, omega: float, gyro_start: int = 1_040_000_000
    ) -> tuple[Path, Path]:
        dataset = root / "dataset"
        dataset.mkdir(parents=True)
        header = (
            "index,filename,timestamp_ns,header_stamp_ns,global_timestamp,"
            "global_timestamp_ns,system_time,frame_number,metadata\n"
        )
        frames = [
            (0, 1_000_000_000),
            (2, 1_050_000_000),
            (100, 1_200_000_000),
            (101, 1_210_000_000),
        ]
        body = "".join(
            f"{index},{index:06d}.png,1,1,1,{stamp},1,{index},meta\n" for index, stamp in frames
        )
        (dataset / "rgb_timestamps.csv").write_text(header + body, encoding="utf-8")
        imu_header = (
            "timestamp_ns,header_stamp_ns,angular_velocity_x,angular_velocity_y,angular_velocity_z,"
            "linear_acceleration_x,linear_acceleration_y,linear_acceleration_z,global_timestamp,"
            "global_timestamp_ns,system_time,frame_number,metadata\n"
        )
        imu = []
        for offset in range(0, 300_000_000, 10_000_000):
            stamp = gyro_start + offset
            imu.append(f"{stamp},{stamp},{omega},0,0,0,0,9.81,1,{stamp},1,1,meta")
        payload = imu_header + "\n".join(imu) + "\n"
        (dataset / "gyro.csv").write_text(payload, encoding="utf-8")
        (dataset / "accel.csv").write_text(payload, encoding="utf-8")
        manifest = root / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "recording": "clip",
                    "anchor_frame": 2,
                    "anchor_timestamp_ns": 1_050_000_000,
                    "rotation_wc2": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                    "gravity": {
                        "source": "imu-rest",
                        "depends_on_rgbd": False,
                        "down_color": [0, 0, 1],
                        "selected_period_s_from_frame0": [0.04, 0.08],
                        "half_period_direction_deg": 0.01,
                        "rest_midpoint_to_anchor_deg": 0.02,
                    },
                }
            ),
            encoding="utf-8",
        )
        return dataset, manifest
