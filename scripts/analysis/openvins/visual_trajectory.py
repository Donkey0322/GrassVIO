"""Create and normalize the RGB-D visual trajectory for OpenVINS comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.trajectory.odometry import run
from channels.trajectory.io import TrajectoryDataError, write_trajectory, write_tum
from channels.trajectory.visual import load_visual_trajectory
from extract.repo import repo_root
from scripts.analysis.trajectory_world import REFERENCE_POSES

REPO = repo_root()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run RGB-D visual odometry and write a normalized camera trajectory "
            "that shares its schema with the OpenVINS recorder."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="GrassVIO extract directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory. Default: out/analysis/openvins/<recording>/visual",
    )
    parser.add_argument("--method", choices=("orb", "sift"), default="sift")
    parser.add_argument(
        "--reliability",
        choices=("off", "residual", "spatial", "random"),
        default="off",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--frames", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    dataset = args.dataset.resolve()
    output = (
        args.out or REPO / "out" / "analysis" / "openvins" / dataset.name / "visual"
    ).resolve()
    raw_output = output / "internal/rgbd_raw"
    command = (
        "python -m scripts.analysis.openvins.visual_trajectory "
        f"--dataset {dataset} --out {output} --method {args.method} "
        f"--reliability {args.reliability} --seed {args.seed} "
        f"--stride {args.stride} --frames {args.frames}"
    )
    try:
        summary = run(
            dataset,
            raw_output,
            stride=args.stride,
            frame_limit=args.frames,
            command=command,
            method=args.method,
            reliability=args.reliability,
            reliability_seed=args.seed,
            export_world=False,
        )
        points = load_visual_trajectory(raw_output / REFERENCE_POSES)
        output.mkdir(parents=True, exist_ok=True)
        camera_path = output / "visual_camera_trajectory.csv"
        tum_path = output / "visual_camera_trajectory.tum"
        write_trajectory(camera_path, points)
        write_tum(tum_path, points, points[0].timestamp_ns)
        metadata = {
            "format": "grassvio-trajectory-v1",
            "backend": "visual_rgbd",
            "source_extract": str(dataset),
            "method": args.method,
            "reliability": args.reliability,
            "random_seed": args.seed if args.reliability == "random" else None,
            "stride": args.stride,
            "frame_limit": args.frames,
            "points": len(points),
            "status": summary.status,
            "raw_trajectory": str(raw_output / REFERENCE_POSES),
            "role": "reference-camera intermediate for the OpenVINS rigid fit",
            "coordinate_frame": "reference RGB camera; intermediate for backend registration",
            "public_world": (
                "scripts.analysis.openvins.compare registers this fit into "
                "grassvio-world-frame-v1 when the recording anchor is available"
            ),
            "camera_trajectory": str(camera_path),
            "camera_tum": str(tum_path),
        }
        (output / "trajectory_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
    except (FeatureError, TrajectoryDataError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"visual poses: {len(points)}")
    print(f"camera trajectory: {camera_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
