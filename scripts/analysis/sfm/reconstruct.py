"""Reconstruct one recording and export a GrassVIO world product when it is valid.

RGB poses and structure are estimated first. Initial-frame registered depth
supplies metres only when that scale passes the dispersion check. The world
export uses the sidecar of this recording and does not replace a missing
anchor with another frame.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np

from channels.sfm.pipeline import SfmConfig, reconstruct_recording
from extract.cli import extract
from extract.repo import repo_root
from scripts.analysis.sfm.world_export import (
    alignment_transform,
    export_world,
    write_world_cloud,
    write_world_depth_map,
)

_DUAL_IMU = ("out", "analysis", "visual_inertial", "dual_imu")
_PRESENTATION = ("out", "presentation", "world_frame")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Extracted recording directory.")
    parser.add_argument("--bag", type=Path, help="A .db3 recording. It is extracted if needed.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--world-frame", type=Path, help="This recording's GrassVIO sidecar.")
    parser.add_argument("--comparison", type=Path, help="RGB-D and IMU world trajectory CSV.")
    parser.add_argument("--stride", type=int, default=25)
    parser.add_argument("--support-frames", type=int, default=25)
    parser.add_argument("--adaptive-step", type=int, default=5)
    parser.add_argument("--no-adaptive", action="store_true")
    parser.add_argument(
        "--force", action="store_true", help="Ignore a matching reconstruction cache."
    )
    parser.add_argument(
        "--reextract",
        action="store_true",
        help="Extract --bag again even when rgb_timestamps.csv already exists.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        dataset = resolve_dataset(args.dataset, args.bag, args.reextract)
        world_frame = args.world_frame or discover_sidecar(dataset.name)
        comparison = args.comparison
        if comparison is None and world_frame is not None:
            sibling = world_frame.with_name("world_trajectory.csv")
            if sibling.is_file():
                comparison = sibling
        anchor = anchor_frame(world_frame) if world_frame is not None else None
        config = SfmConfig(
            stride=args.stride,
            support_frames=args.support_frames,
            adaptive=not args.no_adaptive,
            adaptive_step=args.adaptive_step,
            anchor_frame=anchor,
        )
        reconstruction = reconstruct_recording(dataset, args.out, config, force=args.force)
        status = publish(
            dataset,
            args.out,
            reconstruction.payload,
            reconstruction.points,
            world_frame,
            comparison,
            anchor,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {args.out}")
    print(
        f"registered {status['registered_frames']}/{status['selected_frames']} "
        f"world={status['world_export']} depth_map={status['depth_map_sfm']}"
    )
    return 0


def resolve_dataset(dataset: Path | None, bag: Path | None, reextract: bool) -> Path:
    """Use an extract, or create one from ``bag`` with the existing extractor."""
    if dataset is None and bag is None:
        raise ValueError("provide --dataset or --bag")
    if bag is not None:
        if bag.suffix != ".db3" or not bag.is_file():
            raise ValueError(f"{bag} is not a readable .db3 recording")
        extracted = repo_root() / "out" / "extract" / bag.stem
        if reextract or not (extracted / "rgb_timestamps.csv").is_file():
            extract(bag, extracted, False)
        if dataset is None:
            return extracted
    if dataset is None or not (dataset / "rgb_timestamps.csv").is_file():
        raise ValueError(f"{dataset} has no rgb_timestamps.csv")
    return dataset


def discover_sidecar(recording: str) -> Path | None:
    """Return this recording's sidecar when its recording id matches."""
    root = repo_root()
    candidates = (
        root.joinpath(*_DUAL_IMU, recording, "world_frame.json"),
        root.joinpath(*_PRESENTATION, recording, "world_frame.json"),
    )
    for path in candidates:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text())
        if payload.get("recording") == recording and payload.get("format") == (
            "grassvio-world-frame-v1"
        ):
            return path
    return None


def anchor_frame(path: Path) -> int | None:
    """Read the sidecar reference frame. A bad sidecar does not invent a substitute."""
    loaded: Any = json.loads(path.read_text())
    if not isinstance(loaded, dict):
        return None
    payload = cast(dict[str, Any], loaded)
    reference = payload.get("reference")
    if not isinstance(reference, dict) or "frame" not in reference:
        return None
    return int(cast(dict[str, Any], reference)["frame"])


def publish(
    dataset: Path,
    output: Path,
    payload: dict[str, Any],
    points: np.ndarray,
    world_frame: Path | None,
    comparison: Path | None,
    anchor: int | None,
) -> dict[str, Any]:
    """Export world products or record why they were left in the SfM frame."""
    registered = [int(frame) for frame in payload.get("registered_frames", [])]
    selected = [int(frame) for frame in payload.get("selected_frames", [])]
    usable = payload.get("metric_scale", {}).get("usable") is True
    status: dict[str, Any] = {
        "recording": dataset.name,
        "reconstruction": str((output / "internal" / "reconstruction.json").resolve()),
        "pose_units": payload.get("pose_units"),
        "metric_scale_usable": usable,
        "selected_frames": len(selected),
        "registered_frames": len(registered),
        "unregistered_frames": payload.get("unregistered_frames", []),
        "anchor_frame": anchor,
        "sampling": payload.get("sampling"),
        "adaptive_is_different_window": payload.get("adaptive_is_different_window", False),
        "original_selected_frames": len(payload.get("original_selected_frames", [])),
        "coarse_unregistered_frames": payload.get("coarse_unregistered_frames", []),
        "validation_median_px": payload.get("diagnostics", {}).get("validation_median_px"),
        "validation_p90_px": payload.get("diagnostics", {}).get("validation_p90_px"),
        "depth_used_in_pose_or_bundle_fit": False,
        "imu_used_in_reconstruction": False,
        "world_export": "blocked",
        "depth_map_sfm": "blocked",
        "depth_map_world": "blocked",
        "comparison": "blocked",
    }
    map_status = output / "internal" / "map" / "registered_map.json"
    if usable and map_status.is_file():
        status["depth_map_sfm"] = "written"
        status["depth_map_sfm_path"] = str(map_status.resolve())
    elif not usable:
        status["depth_map_sfm_reason"] = (
            "metric scale is not usable, so the depth map stays unposed"
        )
    else:
        status["depth_map_sfm_reason"] = "no registered depth map was written"
    if not usable:
        status["world_export_reason"] = (
            "metric scale is missing or failed the dispersion check; "
            "the raw reconstruction was kept"
        )
        status["comparison_reason"] = status["world_export_reason"]
    elif world_frame is None or anchor is None:
        status["world_export_reason"] = (
            "this recording has no verified GrassVIO world sidecar, "
            "so poses stayed in the SfM frame"
        )
        status["comparison_reason"] = status["world_export_reason"]
    elif anchor not in registered:
        status["world_export_reason"] = (
            f"anchor f{anchor} was not registered; world export was not switched to another frame"
        )
        status["comparison_reason"] = status["world_export_reason"]
    else:
        world_dir = output / "world"
        try:
            summary = export_world(
                dataset,
                output / "internal" / "reconstruction.json",
                world_frame,
                world_dir,
                comparison,
            )
            transform = alignment_transform(world_dir / "world_frame.json")
            count = write_world_cloud(points, transform, world_dir / "structure_world.ply")
        except (OSError, ValueError, KeyError) as exc:
            status["world_export_reason"] = str(exc)
            status["comparison_reason"] = str(exc)
        else:
            status["world_export"] = "written"
            status["world_points"] = count
            status["alignment_mode"] = summary.get("alignment_mode")
            status["scored_sample_count"] = summary.get("scored_sample_count")
            if comparison is None:
                status["comparison"] = "skipped"
                status["comparison_reason"] = "no RGB-D or IMU comparison trajectory was provided"
            else:
                status["comparison"] = "written"
            samples = output / "internal" / "depth_samples.npz"
            if samples.is_file():
                with np.load(samples) as saved:
                    cloud = np.array(saved["points"])
                if len(cloud):
                    write_world_depth_map(cloud, transform, world_dir / "depth_map")
                    status["depth_map_world"] = "written"
                else:
                    status["depth_map_world_reason"] = "the metric depth sample cloud is empty"
            else:
                status["depth_map_world_reason"] = "no metric depth samples were saved"
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    (output / "summary.md").write_text(_markdown(status))
    return status


def _markdown(status: dict[str, Any]) -> str:
    lines = [
        f"# {status['recording']} SfM",
        "",
        f"Registered views: {status['registered_frames']} / {status['selected_frames']}.",
        (
            "Adaptive retry used a separate shorter window around "
            f"{status['coarse_unregistered_frames']}."
            if status.get("adaptive_is_different_window")
            else "Sampling: ordinary stride."
        ),
        f"Pose units: {status['pose_units']}.",
        f"World export: {status['world_export']}.",
        f"SfM-frame depth map: {status['depth_map_sfm']}.",
        f"GrassVIO-world depth map: {status['depth_map_world']}.",
        f"Comparison: {status['comparison']}.",
        "",
    ]
    seen: set[str] = set()
    for key in (
        "world_export_reason",
        "depth_map_sfm_reason",
        "depth_map_world_reason",
        "comparison_reason",
    ):
        text = str(status.get(key) or "")
        if text and text not in seen:
            seen.add(text)
            lines.append(text)
            lines.append("")
    lines.append("Depth and IMU were not used in the pose or bundle fit.")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
