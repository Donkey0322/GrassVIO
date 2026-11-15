"""Wind validation: known warp positions, missing scores, and which points count."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.simulation.deformation import wind_frames, wind_position
from scripts.analysis.rgbd.reliability.validate import (
    Review,
    cue_activity,
    pair_comparisons,
    read_review,
    real_csv_rows,
    real_rows,
)
from scripts.analysis.rgbd.reliability.wind_bias import PointRow


def _review(point: str, label: str, **changes: object) -> Review:
    values: dict[str, object] = {
        "recording": "rec",
        "source_frame": 1,
        "target_frame": 2,
        "point_id": point,
        "object_id": point.lower(),
        "event_id": "gust" if label == "moving" else "",
        "corner_index": len(point),
        "track_start": 0,
        "human_label": label,
        "same_part": "yes",
        "tracking_status": "tracked_correctly",
        "include": True,
        "exclusion_reason": "",
        "reference_image": "",
        "basis": "",
    }
    values.update(changes)
    return Review(**values)  # type: ignore[arg-type]


def _score_row(residual: str, depth: str) -> dict[str, str]:
    return {
        "residual_px": residual,
        "source_depth_m": depth,
        "residual_only": "0.5" if residual else "",
        "reliability_time_neutral": "0.832018",
        "reliability": "0.832018",
    }


def _point(track: int, **cues: float) -> PointRow:
    base = {
        "spatial": 1.0,
        "deformation": 1.0,
        "temporal": 1.0,
        "persistence": 1.0,
        "depth": 1.0,
        "appearance": 1.0,
    }
    base.update(cues)
    return PointRow(
        track,
        "still",
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        residual_only=1.0,
        temporal_off=0.9,
        full=0.9,
        **base,
    )


class KnownWarpTests(unittest.TestCase):
    def test_known_position_shows_the_same_texture(self) -> None:
        rng = np.random.default_rng(3)
        image = cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (0, 0), 1.5)
        _original, first, second = wind_frames(image, 160.0)

        def sample(picture: np.ndarray, x: float, y: float) -> float:
            return float(cv2.getRectSubPix(picture.astype(np.float32), (1, 1), (x, y))[0, 0])

        for frame, phase in ((first, 0.0), (second, math.pi / 2)):
            known: list[float] = []
            unmoved: list[float] = []
            for source in ((220.4, 60.2), (280.0, 150.7), (250.5, 30.0), (300.2, 200.9)):
                x, y = wind_position(source[0], source[1], 160.0, phase)
                original = sample(image, *source)
                known.append(abs(sample(frame, x, y) - original))
                unmoved.append(abs(sample(frame, *source) - original))
            self.assertLess(max(known), 3.0)
            self.assertGreater(sum(unmoved), 4 * sum(known))

    def test_still_side_barely_moves(self) -> None:
        x, y = wind_position(40.0, 50.0, 160.0, math.pi / 2)
        self.assertLess(math.hypot(x - 40.0, y - 50.0), 0.05)


class RealRowTests(unittest.TestCase):
    def test_missing_depth_is_reported_missing_not_default(self) -> None:
        reviews = [_review("S1", "static")]
        scores = {("rec", 1, 2, "S1", 2): _score_row("", "")}
        rows = real_rows(reviews, scores, {"rec": Path("scores.csv")}, {})
        self.assertEqual(rows[0].score_state, "missing_depth")
        self.assertFalse(rows[0].valid)
        self.assertIn("invalid_depth", rows[0].reasons)
        table = real_csv_rows(rows)[0]
        self.assertEqual(table["reliability_full"], "missing")
        self.assertEqual(table["fused_temporal_neutral"], "missing")

    def test_unreviewed_part_is_not_scored_and_not_valid(self) -> None:
        reviews = [
            _review(
                "G1",
                "uncertain",
                same_part="unknown",
                include=False,
                exclusion_reason="cannot_identify_part",
            )
        ]
        rows = real_rows(reviews, {}, {}, {})
        self.assertEqual(rows[0].score_state, "not_scored")
        self.assertEqual(real_csv_rows(rows)[0]["residual_only"], "not_scored")
        self.assertFalse(rows[0].valid)

    def test_pair_needs_a_valid_moving_point(self) -> None:
        reviews = [
            _review("L1", "moving"),
            _review("S1", "static"),
            _review("S22", "static"),
            _review("G1", "moving", target_frame=3, same_part="no"),
        ]
        scores = {
            ("rec", 1, 2, "L1", 2): _score_row("7.0", "0.5"),
            ("rec", 1, 2, "S1", 2): _score_row("0.1", "1.0"),
            ("rec", 1, 2, "S22", 3): _score_row("", ""),
            ("rec", 1, 3, "G1", 2): _score_row("3.0", "0.7"),
        }
        rows = real_rows(reviews, scores, {"rec": Path("scores.csv")}, {})
        found = pair_comparisons(rows)
        self.assertEqual(len(found), 1)
        self.assertEqual([row.review.point_id for row in found[0].moving], ["L1"])
        self.assertEqual([row.review.point_id for row in found[0].statics], ["S1"])
        self.assertEqual([row.review.point_id for row in found[0].statics_missing], ["S22"])


class TermTests(unittest.TestCase):
    def test_reports_terms_that_varied(self) -> None:
        points = [_point(1, spatial=0.5, temporal=0.7), _point(2)]
        varying, constant = cue_activity(points, "temporal_off")
        self.assertEqual(varying, ["spatial"])
        self.assertIn("temporal=1 (fixed)", constant)
        varying, _constant = cue_activity(points, "full")
        self.assertEqual(varying, ["spatial", "temporal"])
        self.assertEqual(cue_activity(points, "residual_only"), (["residual"], []))

    def test_review_table_needs_all_columns(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "review.csv"
            path.write_text("recording,point_id\nrec,L1\n", encoding="utf-8")
            with self.assertRaises(FeatureError):
                read_review(path)


if __name__ == "__main__":
    unittest.main()
