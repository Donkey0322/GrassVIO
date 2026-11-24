# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false
"""Render a short sequence and score one fixed policy. This does not search weights."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from channels.calibration import COLOR
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.pose.pnp import estimate_pose, rotation_angle_deg
from channels.rgbd.reliability.joint_weights import Policy, fuse_scores, select_kept
from channels.rgbd.reliability.matches import match_cues
from channels.rgbd.reliability.scoring import PredictedMotion
from channels.rgbd.simulation.sequence import read_color, render_sequence, texture_hash
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.loop import load_labeled_matches
from scripts.analysis.rgbd.reliability.source_selection import resolve_execution_sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate one fixed policy on a short new source.")
    parser.add_argument("--source", required=True, help="RECORDING:FRAME")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=3)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    recording, separator, frame = str(args.source).partition(":")
    if separator != ":" or not frame.isdigit():
        print("error: --source must be RECORDING:FRAME", file=sys.stderr)
        return 2
    try:
        path = evaluate_fixed_source(
            recording=recording,
            frame=int(frame),
            destination=args.out,
            frames=int(args.frames),
        )
    except (OSError, FeatureError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


def evaluate_fixed_source(
    *, recording: str, frame: int, destination: Path, frames: int = 3
) -> Path:
    """Render, match, filter with the frozen policy, and solve both pose sets."""
    if frames < 2:
        raise FeatureError("the fixed-policy check needs at least two frames")
    image_path = repo_root() / "out" / "extract" / recording / "rgb" / f"{frame:06d}.png"
    if not image_path.is_file():
        raise FeatureError(f"source image is missing: {image_path}")
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    sources = resolve_execution_sources(
        [{"recording": recording, "source_frame": frame, "sha256": digest}],
        repo_root() / "out" / "extract",
    )
    source = sources[0]
    texture = read_color(Path(str(source["path"])))
    destination.mkdir(parents=True, exist_ok=True)
    sequence_dir = destination / "sequence"
    rendered = render_sequence(
        texture_bgr=texture,
        recording=recording,
        source_frame=frame,
        motion="translation",
        wind="none",
        simulation_seed=11,
        frames=frames,
        destination=sequence_dir,
        texture_hash=texture_hash(texture),
    )
    loop = json.loads(
        (repo_root() / "data" / "experiments" / "reliability_loop.json").read_text(encoding="utf-8")
    )
    matches, _labels, depth, _key = load_labeled_matches(
        rendered.path,
        rendered.homographies,
        rendered.field,
        0,
        1,
        0,
        float(loop["dynamic_motion_px"]),
        float(loop["correspondence_px"]),
        float(loop["correspondence_sensitivity_px"]),
        int(loop["border_px"]),
    )
    cache = rendered.path / "cache" / "matches" / "pair_0000.npz"
    if not cache.is_file():
        raise FeatureError(f"missing match cache {cache}; render the sequence before scoring")
    if len(matches) < 6:
        raise FeatureError(f"pair 0 has {len(matches)} matches, fewer than the pose minimum")
    policy = _fixed_policy()
    camera = COLOR.matrix()
    unfiltered = estimate_pose(tuple(matches), depth, camera)
    cues = match_cues(
        matches,
        depth,
        PredictedMotion(rotation=np.eye(3), translation=np.zeros(3)),
        camera,
    )
    scores = fuse_scores(
        np.array([np.nan if cue.spatial_cue is None else cue.spatial_cue for cue in cues]),
        np.array([np.nan if cue.deformation_cue is None else cue.deformation_cue for cue in cues]),
        np.ones(len(cues)),
        np.ones(len(cues)),
        np.array([np.nan if cue.residual_only is None else cue.residual_only for cue in cues]),
        policy,
    )
    kept = select_kept(
        scores, np.array([cue.scorable for cue in cues]), policy.threshold, policy.retain
    )
    filtered_matches = tuple(matches[int(index)] for index in kept)
    filtered = (
        estimate_pose(filtered_matches, depth, camera) if len(filtered_matches) >= 6 else None
    )
    rows = [
        _result_row(
            recording,
            frame,
            str(source["sha256"]),
            "unfiltered",
            len(matches),
            len(matches),
            unfiltered,
        ),
        _result_row(
            recording,
            frame,
            str(source["sha256"]),
            policy.policy_id,
            len(matches),
            int(len(kept)),
            filtered,
        ),
    ]
    path = destination / "fixed_policy_results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (destination / "fixed_policy_inputs.json").write_text(
        json.dumps(
            {
                "recording": recording,
                "source_frame": frame,
                "sha256": str(source["sha256"]),
                "match_cache": str(cache),
                "policy_id": policy.policy_id,
                "weights_searched": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _fixed_policy() -> Policy:
    document = json.loads(
        (repo_root() / "data" / "experiments" / "reliability_prior_robustness.json").read_text(
            encoding="utf-8"
        )
    )
    policy = document["repair_policy"]
    return Policy(
        str(policy["policy_id"]),
        float(policy["spatial"]),
        float(policy["deformation"]),
        float(policy["temporal"]),
        float(policy["persistence"]),
        float(policy["residual"]),
        float(policy["threshold"]),
        float(policy["retain"]),
        "fixed-config",
    )


def _result_row(
    recording: str,
    frame: int,
    digest: str,
    name: str,
    matches: int,
    kept: int,
    pose: object,
) -> dict[str, object]:
    ok = bool(getattr(pose, "ok", False))
    rotation = getattr(pose, "rotation", None)
    return {
        "recording": recording,
        "source_frame": frame,
        "sha256": digest,
        "set": name,
        "matches": matches,
        "kept": kept,
        "with_depth": getattr(pose, "with_depth", ""),
        "inliers": getattr(pose, "inliers", ""),
        "pose_ok": ok,
        "rotation_deg": "" if rotation is None else rotation_angle_deg(rotation),
    }


if __name__ == "__main__":
    raise SystemExit(main())
