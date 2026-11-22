"""One extracted recording becomes a reviewable OpenVINS dataset."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from channels.openvins.export import export_recording
from scripts.analysis.openvins.export import parse_args


class ExportTests(unittest.TestCase):
    def test_command_line_requires_an_extract_path(self) -> None:
        args = parse_args(["--input", "out/extract/recording"])
        self.assertEqual(args.input, Path("out/extract/recording"))

    def test_export_writes_data_and_config(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            extract = root / "recording"
            (extract / "rgb").mkdir(parents=True)
            (extract / "rgb" / "000000.png").write_bytes(b"image")
            (extract / "rgb_timestamps.csv").write_text(
                "index,filename,timestamp_ns,global_timestamp_ns\n0,000000.png,20,20\n",
                encoding="utf-8",
            )
            (extract / "gyro.csv").write_text(
                "timestamp_ns,global_timestamp_ns,"
                "angular_velocity_x,angular_velocity_y,angular_velocity_z\n"
                "10,10,0,0,1\n",
                encoding="utf-8",
            )
            (extract / "accel.csv").write_text(
                "timestamp_ns,global_timestamp_ns,"
                "linear_acceleration_x,linear_acceleration_y,linear_acceleration_z\n"
                "10,10,0,0,9.8\n",
                encoding="utf-8",
            )
            output = root / "openvins"
            summary = export_recording(extract, output)

            with (output / "images.csv").open(newline="", encoding="utf-8") as handle:
                images = list(csv.DictReader(handle))
            with (output / "imu.csv").open(newline="", encoding="utf-8") as handle:
                imu = list(csv.DictReader(handle))
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))

            self.assertEqual(summary.time_origin_ns, 10)
            self.assertEqual(images[0]["timestamp_ns"], "10")
            self.assertEqual(imu[0]["timestamp_ns"], "0")
            self.assertEqual(manifest["camera"]["frames"], 1)
            self.assertEqual(manifest["imu"]["merge_policy"], "linear")
            self.assertTrue((output / "config" / "estimator_config.yaml").is_file())


if __name__ == "__main__":
    unittest.main()
