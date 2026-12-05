"""Publish simulation-world tables from persisted reliability trajectories."""

from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from extract.frames import read_frames
from scripts.analysis.trajectory_world import SIMULATION_FORMAT
from scripts.plot import simulation_frames as sim


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def publish(
    source: Path,
    destination: Path,
    family: str,
    simulation_root: Path,
    *,
    source_paths: dict[str, Path] | None = None,
) -> None:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    rows = _read(source)
    cases = {}
    contexts = {}
    if family in ("loop", "trajectory", "ablation"):
        groups.update(_groups(rows, "case_id"))
        cases = {row["case_id"]: row for row in _read(source.parent / "cases.csv")}
    elif family == "tuning":
        groups.update(_groups(rows, "sequence_id"))
        manifest = json.loads((source.parent / "manifest.json").read_text())
        contexts = {item["id"]: item["context_hash"] for item in manifest["sequences"]}
    else:
        groups.update(_groups(rows, "recording"))
    converted: list[dict[str, str]] = []
    sequences: dict[str, Any] = {}
    cached: dict[str, Any] = {}
    for key, group in groups.items():
        embedded = family in ("tuning", "prior_robustness") and (
            "truth_x_m" in group[0] or "truth_world_x_m" in group[0]
        )
        if cases:
            case = cases[key]
            sequence_id = case["sequence_id"]
            route = "motion" if family == "trajectory" else "route"
            expected = {col: case[col] for col in ("recording", "source_frame", route, "wind")}
            expected["frames"] = case["frame_count"]
            sequence = sim.resolve_sequence(simulation_root, sequence_id, exact=True)
            meta = sim.check_sequence_identity(sequence, expected)
            evidence = {"case_id": key, "identity": expected}
        elif family == "tuning":
            if key not in contexts:
                raise ValueError(f"{source}: {key} is absent from the saved run manifest")
            sequence = simulation_root / key
            marker = sequence / "truth/input.json"
            doc = json.loads(marker.read_text())
            stamps = read_frames(sequence / "dataset/rgb_timestamps.csv")
            if len(stamps) < 2 or stamps[0].global_timestamp_ns != 0:
                raise ValueError(f"{sequence}: invalid simulation clock")
            interval = stamps[1].global_timestamp_ns
            if any(row.global_timestamp_ns != row.index * interval for row in stamps):
                raise ValueError(f"{sequence}: nonuniform simulation clock")
            meta = {
                "recording": group[0]["recording"],
                "frames": len(stamps),
                "interval_ns": interval,
            }
            evidence = {"run_context": contexts[key], "sequence_fingerprint": doc["fingerprint"]}
        else:
            if key not in cached:
                if source_paths is None:
                    cached[key] = sim.stage_sequence(source.parent, simulation_root, key, family)
                else:
                    sequence = source_paths[key]
                    meta = sim.check_sequence_identity(sequence, {"recording": key})
                    cached[key] = sequence, meta, {"runtime_sequence": str(sequence.resolve())}
            sequence, meta, evidence = cached[key]
        if family == "corruption":
            # Historical corruption tables store estimates only. The injected
            # frame geometry is checked against the stage before supplying truth.
            from channels.rgbd.simulation.sequence import load_views
            from channels.rgbd.trajectory.evaluation import truth_trajectory

            canonical = group[0].get("coordinate_frame") == SIMULATION_FORMAT
            cols = tuple(f"world_{c}" for c in sim.COLUMNS) if canonical else sim.COLUMNS
            poses = load_views(sequence / "truth/poses.csv")
            truth = poses if canonical else truth_trajectory(poses)
            support = {int(row["frame"]) for row in group}
            truth_rows: list[dict[str, str]] = []
            for frame in sorted(support):
                center = truth[frame].center
                if center is None:
                    raise ValueError(f"{sequence}: missing truth center at f{frame}")
                truth_rows.append(
                    {
                        **group[0],
                        "frame": str(frame),
                        "method": "ground-truth",
                        "reached": "yes",
                        "timestamp_ns": str(frame * int(meta["interval_ns"])),
                        **dict(zip(cols, map(str, center), strict=True)),
                    }
                )
            group = [*group, *truth_rows]
            count = len(group) - len(truth_rows)
        else:
            count = len(group)
        _, output, payload = sim.checked_world_rows(
            group,
            sequence,
            meta,
            source,
            evidence,
            embedded_truth=embedded,
        )
        converted.extend(output[:count])
        info = sequences.setdefault(
            sequence.name,
            {
                "recording": meta["recording"],
                "sequence_input": meta,
                "source_pose_table": payload["source_pose_table"],
                "source_pose_sha256": payload["source_pose_sha256"],
                "transform": payload["camera0_to_simulation_world"],
                "reference": payload["reference"],
                "groups": 0,
            },
        )
        info["groups"] += 1
    if len(converted) != len(rows):
        raise ValueError(f"{source}: export changed row count")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sim.write_rows(destination, converted)
    sidecar = destination.with_suffix(".world_frame.json")
    sidecar.write_text(
        json.dumps(
            {
                "format": SIMULATION_FORMAT,
                "position_unit": "m",
                "row_count": len(rows),
                "rotation": "world_from_camera_rij maps current camera axes into simulation world",
                "source_table": str(source.resolve()),
                "sequences": sequences,
            },
            indent=2,
        )
        + "\n"
    )


def publish_in_place(
    path: Path,
    family: str,
    simulation_root: Path,
    *,
    sources: dict[str, Path] | None = None,
) -> None:
    """Keep the solver table under internal and atomically install its checked export."""
    temporary = path.with_name(f".{path.stem}.world.partial.csv")
    publish(path, temporary, family, simulation_root, source_paths=sources)
    old = path.parent / "internal" / f"{path.stem}_camera0.csv"
    old.parent.mkdir(exist_ok=True)
    shutil.copy2(path, old)
    tmp_sidecar = temporary.with_suffix(".world_frame.json")
    payload = json.loads(tmp_sidecar.read_text())
    payload["source_table"] = old.relative_to(path.parent).as_posix()
    tmp_sidecar.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)
    tmp_sidecar.replace(path.with_suffix(".world_frame.json"))


def _groups(rows: list[dict[str, str]], key: str) -> dict[str, list[dict[str, str]]]:
    output: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        output[row[key]].append(row)
    return output
