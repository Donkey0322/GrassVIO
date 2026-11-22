from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

from scripts.visualization.app import parse_byte_range
from scripts.visualization.data import (
    Paths,
    VideoProbe,
    build_session,
)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class SessionTests(unittest.TestCase):
    def test_translation_uses_openvins_and_rotation_uses_grassvio(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tracks = root / "drift_axes_openvins.csv"
            base_tracks = root / "drift_axes.csv"
            preview = root / "preview.mp4"
            preview.touch()
            track_fields = [
                "frame",
                "t_s",
                *(f"raw_translation_{axis}_m" for axis in "xyz"),
                *(f"openvins_translation_{axis}_m" for axis in "xyz"),
                *(f"visual_translation_{axis}_m" for axis in "xyz"),
                *(f"raw_rotation_{axis}_deg" for axis in "xyz"),
                *(f"visual_rotation_{axis}_deg" for axis in "xyz"),
                *(f"openvins_rotation_{axis}_deg" for axis in "xyz"),
            ]
            zero_translation = {f"raw_translation_{axis}_m": "0" for axis in "xyz"}
            zero_translation.update({f"visual_translation_{axis}_m": "0" for axis in "xyz"})
            zero_rotation = {f"raw_rotation_{axis}_deg": "0" for axis in "xyz"}
            zero_rotation.update({f"visual_rotation_{axis}_deg": "0" for axis in "xyz"})
            openvins_rotation = {f"openvins_rotation_{axis}_deg": "99" for axis in "xyz"}
            _write_csv(
                tracks,
                track_fields,
                [
                    {
                        "frame": "2",
                        "t_s": "0",
                        "openvins_translation_x_m": "",
                        "openvins_translation_y_m": "",
                        "openvins_translation_z_m": "",
                        **zero_translation,
                        **zero_rotation,
                        **openvins_rotation,
                    },
                    {
                        "frame": "3",
                        "t_s": "0.033",
                        "openvins_translation_x_m": "1",
                        "openvins_translation_y_m": "2",
                        "openvins_translation_z_m": "3",
                        **zero_translation,
                        **zero_rotation,
                        **openvins_rotation,
                    },
                ],
            )
            _write_csv(
                base_tracks,
                [
                    "frame",
                    *(f"compensated_rotation_{axis}_deg" for axis in "xyz"),
                ],
                [
                    {
                        "frame": "2",
                        "compensated_rotation_x_deg": "0",
                        "compensated_rotation_y_deg": "0",
                        "compensated_rotation_z_deg": "0",
                    },
                    {
                        "frame": "3",
                        "compensated_rotation_x_deg": "0",
                        "compensated_rotation_y_deg": "0",
                        "compensated_rotation_z_deg": "10",
                    },
                ],
            )
            paths = Paths(
                dataset=root,
                tracks=tracks,
                preview=preview,
                openvins=None,
            )
            with mock.patch(
                "scripts.visualization.data.probe_video",
                return_value=VideoProbe(30.0, 2, 2 / 30.0, 640, 480),
            ):
                session = build_session(paths)

            labels = cast(dict[str, dict[str, str]], session["source_labels"])
            self.assertEqual(labels["translation"]["compensated"], "OpenVINS")
            self.assertEqual(labels["rotation"]["compensated"], "GrassVIO")
            samples = cast(dict[str, Any], session["samples"])
            rotations = cast(dict[str, list[list[float] | None]], samples["rotation_deg"])
            self.assertEqual(rotations["compensated"][0], [0.0, 0.0, 0.0])
            assert rotations["compensated"][1] is not None
            self.assertAlmostEqual(rotations["compensated"][1][2], 10.0, places=8)

    def test_byte_ranges_are_inclusive_and_checked(self) -> None:
        self.assertEqual(parse_byte_range("bytes=10-19", 100), (10, 19))
        self.assertEqual(parse_byte_range("bytes=90-", 100), (90, 99))
        self.assertEqual(parse_byte_range("bytes=-5", 100), (95, 99))
        with self.assertRaises(ValueError):
            parse_byte_range("bytes=100-101", 100)
        with self.assertRaises(ValueError):
            parse_byte_range("bytes=0-1,4-5", 100)


if __name__ == "__main__":
    unittest.main()
