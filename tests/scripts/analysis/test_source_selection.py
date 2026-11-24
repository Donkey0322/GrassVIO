# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Recording, texture-frame, and wind-segment overrides stay out of display text."""

from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from channels.rgbd.method.errors import FeatureError
from scripts.analysis.rgbd.reliability.source_selection import (
    apply_source_override,
    parse_wind_segment,
)

_dual = importlib.import_module("scripts.analysis.visual_inertial.dual_imu")
_normalized_grid = _dual.__dict__["_normalized_grid"]
_chain_source = _dual.__dict__["_chain_source"]


def _comparison(method: str, source: int, target: int) -> dict[str, str]:
    return {
        "method": method,
        "source_frame": str(source),
        "target_frame": str(target),
        "t0_ns": str(source),
        "t1_ns": str(target),
        "visual_status": "ok",
        "imu_status": "ok",
        "visual_rotation_deg": "1",
        "visual_translation_mm": "1",
        "imu_rotation_deg": "1",
        "imu_translation_mm": "1",
    }


def _pose(source: int, target: int, *, ok: bool = True) -> dict[str, str]:
    row = {
        "pair_index": str(source),
        "target_frame": str(target),
        "t1_ns": str(target),
        "status": "ok" if ok else "failed",
        "r00": "1" if ok else "",
        "r01": "0",
        "r02": "0",
        "r10": "0",
        "r11": "1",
        "r12": "0",
        "r20": "0",
        "r21": "0",
        "r22": "1",
        "tx": "0.1",
        "ty": "0",
        "tz": "0",
    }
    return row


class SourceSelectionTests(unittest.TestCase):
    def test_recordings_and_source_frames_are_exclusive(self) -> None:
        config = {"profiles": {"full": {"recordings": ["a", "b"]}}}
        with self.assertRaises(FeatureError):
            apply_source_override(
                config,
                recordings=["a"],
                sources=["a:1"],
                demo_recording=None,
            )

    def test_a_reversed_wind_segment_is_rejected(self) -> None:
        with self.assertRaises(FeatureError):
            parse_wind_segment("10:4")
        self.assertEqual(parse_wind_segment("4:10"), (4, 10))

    def test_display_text_is_not_part_of_the_source_fingerprint(self) -> None:
        config = {
            "demo_recording": "clip-alpha",
            "profiles": {
                "smoke": {"recordings": ["clip-alpha"]},
                "full": {"recordings": ["clip-alpha"]},
            },
        }
        _resolved, fingerprint = apply_source_override(
            config,
            recordings=["clip-alpha"],
            sources=None,
            demo_recording=None,
        )
        if fingerprint is None:
            raise AssertionError("a recording override must produce a fingerprint")
        encoded = json.dumps(fingerprint)
        self.assertNotIn("Ground truth", encoded)
        self.assertNotIn("sobol", encoded)
        self.assertEqual(fingerprint["recordings"], ["clip-alpha"])

    def test_grids_of_different_lengths_use_the_frame_table(self) -> None:
        for count, name in ((7, "clip-alpha"), (11, "clip-beta")):
            pairs = [(index, index + 1) for index in range(count - 1)]
            rows = [
                _comparison(method, source, target)
                for method in ("orb", "sift", "hog", "bfm")
                for source, target in pairs
            ]
            grid = _normalized_grid(rows, rows, recording=name, expected_pairs=pairs)
            kept = [row for row in grid if row["method"] == "sift"]
            self.assertEqual(len(kept), count - 1)
            self.assertEqual(kept[0]["recording"], name)
            self.assertNotIn(name, ("20260926_102608b", "20260926_155419", "20261007_075947"))

    def test_a_short_chain_stops_at_the_first_gap(self) -> None:
        rows = [_pose(3, 4), _pose(4, 5), _pose(5, 6, ok=False), _pose(6, 7)]
        chained = _chain_source(rows, {"frame": 3, "timestamp_ns": 3}, "short")
        self.assertEqual([item["frame"] for item in chained["samples"]], [3, 4, 5])
        self.assertTrue(chained["truncated"])


class RealWindCliTests(unittest.TestCase):
    def test_dataset_and_policy_are_required(self) -> None:
        module = importlib.import_module("scripts.analysis.visual_inertial.real_wind_comparison")
        with self.assertRaises(SystemExit) as raised:
            module.main([])
        self.assertEqual(raised.exception.code, 2)


class MotionInspectTests(unittest.TestCase):
    def test_inspect_records_two_different_lengths(self) -> None:
        module = importlib.import_module("scripts.analysis.visual_inertial.motion_comparison")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            counts = []
            for name, count, first in (("clip-alpha", 7, 3), ("clip-beta", 11, 0)):
                dataset = root / name
                dataset.mkdir()
                (dataset / "metadata.json").write_text(
                    json.dumps({"source": {"path": f"/recordings/{name}.db3"}}),
                    encoding="utf-8",
                )
                frames = [
                    SimpleNamespace(
                        index=first + offset, global_timestamp_ns=1_000_000_000 + offset
                    )
                    for offset in range(count)
                ]
                path = module.write_inspect(dataset, root / "out" / name, frames)
                payload = json.loads(path.read_text(encoding="utf-8"))
                counts.append(payload["frame_count"])
                self.assertEqual(payload["recording"], name)
                self.assertEqual(payload["first_frame"], first)
                self.assertEqual(payload["pair_count"], count - 1)
                self.assertFalse(payload["poses_estimated"])
            self.assertEqual(counts, [7, 11])


if __name__ == "__main__":
    unittest.main()
