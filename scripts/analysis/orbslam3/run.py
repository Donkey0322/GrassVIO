"""Run the pinned headless RGB-D baseline in Docker and preserve its evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from scripts.analysis.orbslam3.export import ORBSLAM3_REF
from scripts.analysis.orbslam3.report import report

IMAGE = "grassvio-orbslam3:0df83dd"
VOCABULARY = "/opt/ORB_SLAM3/Vocabulary/ORBvoc.txt"
CONTROL = "rgbd_dataset_freiburg1_xyz"


def _environment(image: str, output: Path) -> dict[str, str]:
    identity = subprocess.check_output(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"], text=True
    ).strip()
    command = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        identity,
        "sh",
        "-ec",
        f"""
printf 'upstream_ref='; git rev-parse HEAD
printf 'pangolin_ref='; git -C /opt/Pangolin rev-parse HEAD
printf 'os='; . /etc/os-release; echo "$PRETTY_NAME"
printf 'architecture='; uname -m
printf 'compiler='; c++ --version | head -1
printf 'cmake='; cmake --version | head -1
printf 'boost_serialization='; dpkg-query -W -f='${{Version}}\n' libboost-serialization-dev
printf 'opencv='; pkg-config --modversion opencv4
printf 'eigen='; pkg-config --modversion eigen3
printf 'tum1_settings_sha256='; sha256sum Examples/RGB-D/TUM1.yaml | cut -d' ' -f1
printf 'vocabulary_sha256='; sha256sum {VOCABULARY} | cut -d' ' -f1
""",
    ]
    with (output / "environment.log").open("w") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if completed.returncode:
        raise ValueError("Docker environment probe failed; see environment.log")
    result: dict[str, str] = {}
    for line in (output / "environment.log").read_text().splitlines():
        key, equals, value = line.partition("=")
        if equals:
            result[key] = value
    if result.get("upstream_ref") != ORBSLAM3_REF:
        raise ValueError("image contains a different ORB-SLAM3 commit")
    return {**result, "image": image, "image_id": identity}


def _require_control(control: Path | None, image_id: str) -> None:
    if control is None:
        raise ValueError("GrassVIO runs require --control pointing to the successful full TUM run")
    summary = json.loads((control / "summary.json").read_text())
    manifest = json.loads((control / "run_manifest.json").read_text())
    if (
        summary["dataset"] != CONTROL
        or manifest["status"] != "complete"
        or not summary["overall"]["ok"]
        or manifest["frame_limit"] != 0
        or manifest["environment"]["image_id"] != image_id
    ):
        raise ValueError(
            "control must be a completed TUM run with OK frames from the same Docker image"
        )


def run(source: Path, output: Path, image: str, limit: int, control: Path | None) -> dict[str, Any]:
    source, output = source.resolve(), output.resolve()
    manifest = json.loads((source / "export_manifest.json").read_text())
    if manifest["status"] != "ready" or manifest["upstream_ref"] != ORBSLAM3_REF:
        raise ValueError("input is not ready for the pinned runner")
    if limit < 0 or (limit and manifest["dataset"] != CONTROL):
        raise ValueError("--limit is only available for a nonnegative TUM control smoke run")
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("output must be separate from the prepared input")
    output.mkdir(parents=True, exist_ok=False)
    expected = min(limit, manifest["exported"]) if limit else manifest["exported"]
    metadata: dict[str, Any] = {
        "dataset": manifest["dataset"],
        "status": "setup_failed",
        "prepared_input": str(source),
        "expected_frames": expected,
        "frame_limit": limit,
        "control": str(control.resolve()) if control is not None else None,
        "settings_sha256": hashlib.sha256((source / "camera.yaml").read_bytes()).hexdigest(),
        "feeding": "RGB timestamp-paced playback with no frame dropping",
        "threading": "upstream tracking, local mapping and loop closing; OpenCV threads=1",
    }
    try:
        environment = _environment(image, output)
        metadata["environment"] = environment
        if manifest["dataset"] == CONTROL:
            if metadata["settings_sha256"] != environment["tum1_settings_sha256"]:
                raise ValueError("the TUM control must use the pinned upstream TUM1.yaml")
        else:
            _require_control(control, environment["image_id"])
        command = [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--env",
            "OMP_NUM_THREADS=1",
            "--env",
            "OPENBLAS_NUM_THREADS=1",
            "--mount",
            f"type=bind,src={source},dst=/input,readonly",
            "--mount",
            f"type=bind,src={output},dst=/output",
            environment["image_id"],
            "timeout",
            "--kill-after=10s",
            "240s",
            "orbslam3-rgbd",
            "/input",
            "/output",
            VOCABULARY,
            str(limit),
        ]
        metadata["command"] = command
        metadata["status"] = "run_failed"
        print(f"Running {manifest['dataset']} ({expected} frames) into {output}", flush=True)
        with (output / "runner.log").open("w") as log:
            execution = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        metadata["returncode"] = execution.returncode
        if execution.returncode == 0:
            metadata["status"] = "complete"
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        (output / "setup_error.log").write_text(f"{error}\n")
        metadata["error"] = str(error)
    path = output / "run_manifest.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    summary = report(source, output)
    if metadata["status"] == "complete" and summary["overall"]["submitted"] != expected:
        metadata["status"] = "run_failed"
        metadata["error"] = "tracker table does not cover the expected input count"
        path.write_text(json.dumps(metadata, indent=2) + "\n")
        summary = report(source, output)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--control", type=Path)
    args = parser.parse_args(argv)
    try:
        summary = run(args.input, args.out, args.image, args.limit, args.control)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"run failed: {error}\n")
    print(json.dumps(summary["overall"], indent=2), flush=True)
    return 0 if summary["run_status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
