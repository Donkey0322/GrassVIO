"""Recover native simulator coordinates using the saved sequence's first camera pose."""

# NumPy's linear algebra stubs expose partially unknown members.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from channels.rgbd.method.errors import FeatureError
from channels.rgbd.simulation.sequence import load_views, read_color, texture_hash
from channels.rgbd.trajectory.evaluation import truth_trajectory
from extract.repo import repo_root
from scripts.analysis.rgbd.reliability.loop import assigned_loop_sources, route_views
from scripts.plot.trajectory_frames import XYZ, RigidTransform, invariants

CAMERA = "Camera-0"
WORLD = "Simulation world frame"
COLUMNS = tuple(f"{axis}_m" for axis in XYZ)


def add_options(parser: argparse.ArgumentParser, family: str = "loop") -> None:
    parser.add_argument("--frame", choices=("legacy", "simulation-world"), default="legacy")
    parser.add_argument(
        "--simulation-root",
        type=Path,
        default=repo_root() / "out" / "simulation" / "rgbd" / f"reliability_{family}",
        help="Root containing the saved simulator sequences",
    )


def projection(vertical: int, label: str) -> str:
    if label == WORLD:
        return "Top view (XY)" if vertical == 1 else "Side view (XZ)"
    return "Camera-0 XY" if vertical == 1 else "Camera-0 XZ"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sequence(root: Path, sequence_id: str, *, exact: bool) -> Path:
    if not sequence_id or Path(sequence_id).name != sequence_id:
        raise ValueError(f"invalid sequence ID {sequence_id!r}")
    patterns = [sequence_id] if exact else [sequence_id, f"{sequence_id}_*"]
    paths = [
        candidate
        for pattern in patterns
        for candidate in (*root.glob(pattern), *root.glob(f"*/{pattern}"))
        if (candidate / "truth" / "poses.csv").is_file()
    ]
    if len(paths) != 1:
        raise ValueError(
            f"{root}: expected one saved truth/poses.csv for {sequence_id}, found {len(paths)}"
        )
    return paths[0]


def _check_identity(sequence: Path, expected: Mapping[str, object]) -> dict[str, Any]:
    metadata = _read_json(sequence / "input.json")
    identity = dict(metadata)
    if "wind" in expected and "wind" not in identity:
        identity["wind"] = _read_json(sequence / "truth" / "field.json")["profile"]
    mismatch = [key for key, value in expected.items() if str(identity.get(key)) != str(value)]
    if mismatch:
        raise ValueError(f"{sequence / 'input.json'}: mismatched {', '.join(mismatch)}")
    return metadata


def case_rows(
    rows: list[dict[str, str]], case: dict[str, str], root: Path, source: Path, output: Path
) -> list[dict[str, str]]:
    """Convert a plot case carrying an exact simulator sequence ID."""
    case_id = case["case_id"]
    sequence_id = case.get("sequence_id", "")
    if not sequence_id or not case_id.startswith(f"{sequence_id}_"):
        raise ValueError(f"{source}: {case_id} has no matching saved sequence_id")
    if any(
        row["case_id"] != case_id or row.get("sequence_id", sequence_id) != sequence_id
        for row in rows
    ):
        raise ValueError(f"{source}: trajectory rows do not belong to {case_id}")
    route = "route" if "route" in case else "motion"
    expected = {key: case[key] for key in ("recording", "source_frame", route, "wind")}
    expected["frames"] = case["frame_count"]
    if route == "motion":
        expected["simulation_seed"] = case["simulation_seed"]
    sequence = _sequence(root, sequence_id, exact=True)
    metadata = _check_identity(sequence, expected)
    evidence = {"case": case_id, "source_identity": expected}
    return convert_rows(rows, sequence, metadata, source, output, evidence)


def stage_sequence(
    stage: Path, root: Path, recording: str, experiment: str
) -> tuple[Path, dict[str, Any], dict[str, object]]:
    """Resolve a historical default stage via its command, source assignment and saved route."""
    repo = repo_root()
    commands = stage / "commands.txt"
    lines = commands.read_text(encoding="utf-8").splitlines() if experiment != "corruption" else []
    command = lines[0].split() if lines else []
    if experiment != "corruption" and (
        command[:3] != ["python", "-m", f"scripts.analysis.rgbd.reliability.{experiment}"]
        or len(command) != 5
        or command[3] != "--profile"
    ):
        raise ValueError(f"{commands}: no verifiable default source provenance")
    config_path = repo / "data" / "experiments" / f"reliability_{experiment}.json"
    config = _read_json(config_path)
    loop_path = repo / config["loop_config"]
    loop = _read_json(loop_path)
    assignment_path = repo / "data" / "experiments" / "sources.csv"
    try:
        assignment = assigned_loop_sources(
            loop,
            assignment_path,
            repo / "out" / "extract",
            repo / "data",
            "development",
            recording,
            True,
        )
    except FeatureError as error:
        raise ValueError(str(error)) from error
    if len(assignment) != 1 or assignment[0].get("missing") != "no":
        raise ValueError(f"{assignment_path}: no usable source image assignment for {recording}")
    source_frame = int(str(assignment[0]["frame"]))
    image_path = Path(str(assignment[0]["path"]))
    route = str(config["route"])
    views = route_views(loop, route, None)
    wind = str(config["wind"])
    seed = int(config["field_seed"])
    sequence_id = f"{recording}_f{source_frame:06d}_{route}_{wind}_s{seed}_n{len(views)}"
    sequence = _sequence(root, sequence_id, exact=False)
    metadata = _check_identity(
        sequence,
        {
            "recording": recording,
            "source_frame": source_frame,
            "route": route,
            "wind": wind,
            "frames": len(views),
            "texture_hash": texture_hash(read_color(image_path)),
        },
    )
    saved = load_views(sequence / "truth" / "poses.csv")
    if len(saved) != len(views) or any(
        a.index != b.index
        or not np.allclose(a.center, b.center, atol=1e-9, rtol=0)
        or not np.allclose(a.r_wc, b.r_wc, atol=1e-9, rtol=0)
        for a, b in zip(saved, views, strict=True)
    ):
        raise ValueError(f"{sequence}: saved poses disagree with the configured route")
    evidence = {
        "saved_command": str(commands.resolve()) if command else None,
        "experiment_config": str(config_path),
        "route_config": str(loop_path),
        "source_assignment": str(assignment_path),
        "texture_source": str(image_path),
        "texture_source_sha256": assignment[0]["sha256"],
        "field_seed": seed,
    }
    if experiment == "corruption":
        from scripts.analysis.rgbd.reliability.corrupt import (
            _dataset_digest,  # pyright: ignore[reportPrivateUsage]
        )

        checkpoint = stage / "checkpoints" / recording / "done.json"
        expected = _read_json(checkpoint)["dataset_digest"]
        if expected != _dataset_digest(sequence):
            raise ValueError(f"{checkpoint}: saved dataset digest disagrees with {sequence}")
        evidence["dataset_checkpoint"] = str(checkpoint.resolve())
        evidence["dataset_digest"] = expected
    else:
        cue, pair_count = _verify_stage_cues(stage, sequence, recording)
        evidence["clean_cue_table"] = str(cue.resolve())
        evidence["verified_cached_pairs"] = pair_count
    return sequence, metadata, evidence


def _verify_stage_cues(stage: Path, sequence: Path, recording: str) -> tuple[Path, int]:
    """Cross-check the historical clean stage against cached simulator pair support."""
    decision = _read_json(stage / "decision.json")
    cue = stage / "cues" / recording / "clean" / "prior_0.0.npz"
    cue_metadata = _read_json(cue.with_suffix(".json"))
    if cue_metadata.get("schedule") != decision.get("schedule"):
        raise ValueError(f"{cue}: saved cue schedule disagrees with the decision")
    with np.load(cue) as data:
        counts = data["count"]
        saved_source = data["source"] if "source" in data else None
        if "meta" in data:
            indexes = data["meta"][:, 1:3]
        else:
            indexes = np.column_stack((data["source_index"], data["target_index"]))
    if len(counts) != int(decision["view_count"]) - 1 or not np.array_equal(
        indexes, np.column_stack((np.arange(len(counts)), np.arange(1, len(counts) + 1)))
    ):
        raise ValueError(f"{cue}: cached pair support disagrees with the saved stage")
    for index, count in enumerate(counts):
        cached = sequence / "cache" / "matches" / f"pair_{index:04d}.npz"
        with np.load(cached) as pair:
            points = np.column_stack((pair["x_a"], pair["y_a"]))
        if len(points) != count or (
            saved_source is not None and not np.array_equal(points, saved_source[index, :count])
        ):
            raise ValueError(f"{cue}: saved clean cues disagree with {cached}")
    return cue, len(counts)


def convert_rows(
    rows: list[dict[str, str]],
    sequence: Path,
    metadata: dict[str, Any],
    source: Path,
    output: Path,
    evidence: Mapping[str, object],
    *,
    embedded_truth: bool = False,
) -> list[dict[str, str]]:
    """Transform existing rows and verify their truth against the saved pose sequence."""
    if not rows:
        raise ValueError(f"{source}: no simulation rows to transform")
    poses = sequence / "truth" / "poses.csv"
    views = load_views(poses)
    if (
        not views
        or len(views) != int(metadata["frames"])
        or [v.index for v in views] != list(range(len(views)))
    ):
        raise ValueError(f"{poses}: invalid or incomplete simulator frame support")
    first = views[0]
    transform = RigidTransform(first.r_wc, np.asarray(first.center, dtype=np.float64))
    truth = {point.index: point.center for point in truth_trajectory(views)}
    before: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    after: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    truth_frames: set[int] = set()
    drawn: list[dict[str, str]] = []
    exported: list[dict[str, str]] = []
    interval = int(metadata["interval_ns"])
    for row in rows:
        frame = int(row["frame"])
        target = truth.get(frame)
        if target is None or row.get("recording", metadata["recording"]) != metadata["recording"]:
            raise ValueError(f"{source}: frame {frame} or recording disagrees with {sequence.name}")
        name = "/".join(
            row.get(key, "")
            for key in (
                "condition",
                "prior_deg",
                "magnitude_px",
                "injection_seed",
                "pnp_seed",
                "method",
            )
        ).lstrip("/")
        timestamp = int(row.get("timestamp_ns", frame * interval))
        key = (frame, timestamp)
        rendered = row.copy()
        exported_row = row.copy()
        for prefix in ("", "truth_") if embedded_truth else ("",):
            if not prefix and row["reached"] != "yes":
                continue
            columns = [prefix + col for col in COLUMNS]
            point = np.array([float(row[c]) for c in columns])
            if prefix or row["method"] in {"ground_truth", "ground-truth"}:
                if not np.allclose(point, target, atol=1e-8, rtol=0):
                    raise ValueError(f"{source}: ground truth at f{frame} differs from {poses}")
                truth_frames.add(frame)
            label = name if not prefix else f"{name}/ground truth"
            if key in before.setdefault(label, {}):
                raise ValueError(f"{source}: duplicate {label} frame {frame}")
            world = transform.apply(point)
            before[label][key] = point
            after.setdefault(label, {})[key] = world
            rendered.update(zip(columns, map(str, world.tolist()), strict=True))
            destination_columns = (f"{prefix}sim_world_{col}" for col in COLUMNS)
            exported_row.update(zip(destination_columns, map(str, world.tolist()), strict=True))
        drawn.append(rendered)
        exported.append(exported_row)
    frame_support = {int(row["frame"]) for row in rows}
    if truth_frames != set(range(max(frame_support) + 1)) or truth_frames != frame_support:
        raise ValueError(f"{source}: saved ground truth does not cover the plotted frames")
    validation = invariants(before, after)
    output.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(column for row in exported for column in row))
    with (output / "trajectory_simulation_world.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(exported)
    payload = {
        "format": "grassvio-simulation-world-frame-v1",
        "frame_kind": "simulation-world",
        "position_unit": "m",
        "recording": metadata["recording"],
        "sequence_id": sequence.name,
        "sequence_input": metadata,
        "reference": {"frame": first.index, "timestamp_ns": 0},
        "camera0_to_simulation_world": transform.metadata(),
        "source_trajectory": str(source.resolve()),
        "source_pose_table": str(poses.resolve()),
        "source_pose_sha256": hashlib.sha256(poses.read_bytes()).hexdigest(),
        "alignment": "the saved first camera pose is applied to all curves",
        "evidence": evidence,
        "validation": validation,
    }
    (output / "world_frame.json").write_text(json.dumps(payload, indent=2) + "\n")
    return drawn
