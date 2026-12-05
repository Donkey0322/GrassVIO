"""Resolve a verified export frame and publish saved RGB-D camera poses in meters."""

# Several NumPy linear-algebra members have partially typed stubs.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from channels.calibration import IMU_TO_COLOR
from channels.camera_world import DEFAULT_GRASS_HEIGHT_M
from channels.geometry import camera_pose_world
from channels.imu.io import load_imu_csv
from channels.imu.strapdown import rest_periods, trapezoid_rotation
from channels.rgbd.trajectory.drawing import SpatialFrame, write_trajectory_plot
from channels.rgbd.trajectory.model import TrajectoryNode
from extract.frames import read_frames
from extract.repo import repo_root
from scripts.analysis.world_frame import GravityAnchor, build_ground_frame
from scripts.plot.trajectory_frames import WORLD_COLUMNS, RigidTransform, invariants

RECORDED_FORMAT = "grassvio-world-frame-v1"
SIMULATION_FORMAT = "grassvio-simulation-world-frame-v1"
REFERENCE_POSES = Path("internal/reference_camera_poses.csv")
ROTATION_COLUMNS = tuple(f"r{i}{j}" for i in range(3) for j in range(3))
WORLD_ROTATION_COLUMNS = tuple(f"world_from_camera_{name}" for name in ROTATION_COLUMNS)
WORLD_FORMATS = {RECORDED_FORMAT, SIMULATION_FORMAT}
AnchorPoses = Mapping[int, tuple[int, np.ndarray, np.ndarray]]


def references(nodes: Sequence[TrajectoryNode]) -> dict[int, tuple[int, np.ndarray, np.ndarray]]:
    return {node.index: (node.timestamp_ns, node.position, node.rotation.T) for node in nodes}


def source_frame(
    dataset: Path,
    poses: AnchorPoses,
    metadata_path: Path | None = None,
) -> tuple[RigidTransform, dict[str, Any]]:
    """Register an estimated source basis through its observed reference camera."""
    if not poses:
        raise ValueError(f"{dataset}: poses are empty")
    stamp_path = dataset / "rgb_timestamps.csv"
    stamps = {row.index: row.global_timestamp_ns for row in read_frames(stamp_path)}
    if any(stamps.get(index) != item[0] for index, item in poses.items()):
        raise ValueError(f"{dataset}: pose support disagrees with {stamp_path}")
    dataset_meta_path = dataset / "metadata.json"
    dataset_meta: dict[str, Any] = (
        json.loads(dataset_meta_path.read_text()) if dataset_meta_path.is_file() else {}
    )
    truth = dataset.parent / "truth/poses.csv"
    simulated = dataset_meta.get("scene") == "static_plane" or (
        (dataset.parent / "input.json").is_file()
        and (dataset.parent / "truth/field.json").is_file()
    )
    if simulated:
        if metadata_path is not None:
            raise ValueError("simulated poses use their sibling truth/poses.csv")
        frame = next(iter(poses))
        with truth.open(newline="") as stream:
            truth_rows = {int(row["frame"]): row for row in csv.DictReader(stream)}
        if not poses.keys() <= truth_rows.keys():
            raise ValueError(f"{truth}: does not cover all estimated frames")
        row = truth_rows[frame]
        columns = ("cx_m", "cy_m", "cz_m") if "cx_m" in row else ("x_m", "y_m", "z_m")
        x, y, z = (float(row[name]) for name in columns)
        angles = float(row["roll_deg"]), float(row["pitch_deg"]), float(row["yaw_deg"])
        center, rotation = camera_pose_world((x, y, z), angles)
        metadata: dict[str, Any] = {
            "format": SIMULATION_FORMAT,
            "frame_kind": "simulation-world",
            "recording": dataset.parent.name,
            "position_unit": "m",
            "reference": {"frame": frame, "timestamp_ns": stamps[frame]},
            "source_pose_table": str(truth.resolve()),
            "source_pose_sha256": hashlib.sha256(truth.read_bytes()).hexdigest(),
            "rotation_world_from_camera": rotation.tolist(),
            "translation_world_from_camera_m": center.tolist(),
        }
    else:
        metadata = recorded_frame(dataset, poses, stamps, metadata_path)
    ref = metadata["reference"]
    frame = int(ref["frame"])
    if frame not in poses or int(ref["timestamp_ns"]) != poses[frame][0]:
        raise ValueError(f"{dataset}: reference f{frame} is absent or has a different timestamp")
    _, center, source_from_camera = poses[frame]
    target = RigidTransform(
        np.asarray(metadata["rotation_world_from_camera"], dtype=np.float64),
        np.asarray(metadata["translation_world_from_camera_m"], dtype=np.float64),
    )
    rotation = target.rotation @ source_from_camera.T
    transform = RigidTransform(rotation, target.translation - rotation @ center)
    metadata.update(
        source_stamp_table=str(stamp_path.resolve()),
        source_to_world=transform.metadata(),
        pose_rotation="world_from_camera_rij maps current OpenCV camera axes into world",
    )
    return transform, metadata


def recorded_frame(
    dataset: Path,
    poses: AnchorPoses,
    stamps: Mapping[int, int],
    metadata_path: Path | None,
) -> dict[str, Any]:
    local_metadata = dataset / "world_frame.json"
    candidate = metadata_path or local_metadata
    if metadata_path is None and not local_metadata.is_file():
        candidate = repo_root() / "out/presentation/world_frame" / dataset.name / "world_frame.json"
    if metadata_path is not None or candidate.is_file():
        metadata = json.loads(candidate.read_text())
        frame = int(metadata["reference"]["frame"])
        stamp = int(metadata["reference"]["timestamp_ns"])
        if metadata["format"] != RECORDED_FORMAT or metadata["recording"] != dataset.name:
            raise ValueError(f"{candidate}: expected GrassVIO frame for {dataset.name}")
        if stamps.get(frame) != stamp:
            raise ValueError(f"{candidate}: anchor timestamp disagrees with {dataset}")
        if frame in poses or metadata_path is not None:
            metadata["basis_metadata"] = str(candidate.resolve())
            return metadata
        provenance = metadata.get("gravity_provenance", {})
        fit = provenance.get("fit_parameters")
        if fit:
            anchor = transport_fit_gravity(dataset, metadata, Path(fit), min(poses))
        elif provenance.get("fit_note"):
            anchor = fitted_alignment_anchor(
                dataset, Path(provenance["fit_note"]).parent, min(poses)
            )
        else:
            anchor = read_gravity_for_poses(dataset, poses)
    else:
        anchor = read_gravity_for_poses(dataset, poses)
    _, metadata = build_ground_frame(
        dataset,
        anchor,
        grass_height_m=DEFAULT_GRASS_HEIGHT_M,
        grass_depth_override_m=None,
        image_root=dataset,
    )
    return metadata


def transport_fit_gravity(
    dataset: Path,
    metadata: Mapping[str, Any],
    fit: Path,
    target: int,
) -> GravityAnchor:
    data = json.loads(fit.read_text())
    gyro_path = dataset / "gyro.csv"
    gyro = load_imu_csv(gyro_path, "gyro")
    timestamps = np.array([row["timestamp_ns"] for row in gyro], dtype=np.int64)
    rates = np.array([row["angular_velocity"] for row in gyro])
    source = int(metadata["reference"]["timestamp_ns"])
    stamps = {f.index: f.global_timestamp_ns for f in read_frames(dataset / "rgb_timestamps.csv")}
    stamp = stamps[target]
    covered = (
        len(timestamps) > 1
        and timestamps[0] <= min(source, stamp)
        and (max(source, stamp) <= timestamps[-1])
    )
    if data["recording"] != dataset.name or not covered:
        raise ValueError(
            f"{fit}: no same-recording gyro coverage to transport gravity to f{target}"
        )
    rotation = trapezoid_rotation(
        timestamps,
        rates - np.asarray(data["gyro_bias_rad_s"]),
        float(source),
        float(stamp),
    )
    imu_to_color = IMU_TO_COLOR[:3, :3]
    gravity = imu_to_color @ rotation.T @ imu_to_color.T @ np.array(metadata["gravity_down_camera"])
    return GravityAnchor(
        target,
        stamp,
        gravity / np.linalg.norm(gravity),
        {
            "source": "rgbd_fitted_imu",
            "depends_on_rgbd": True,
            "fit_parameters": str(fit.resolve()),
            "transport": "bias-corrected gyro from verified camera anchor",
            "source_anchor": metadata["reference"],
            "gyro": str(gyro_path.resolve()),
        },
    )


def read_gravity_for_poses(dataset: Path, poses: AnchorPoses) -> GravityAnchor:
    from scripts.analysis.world_frame import read_gravity_anchor

    if (dataset / "gravity_unit_vector.csv").is_file():
        return read_gravity_anchor(dataset)
    gyro_file, accel_file = dataset / "gyro.csv", dataset / "accel.csv"
    gyro, accel = load_imu_csv(gyro_file, "gyro"), load_imu_csv(accel_file, "accel")
    if len(gyro) < 4 or len(accel) < 4:
        raise ValueError(
            f"{dataset}: need gyro.csv and accel.csv with verified rest or gravity metadata"
        )
    gns = np.array([row["timestamp_ns"] for row in gyro], dtype=np.int64)
    ans = np.array([row["timestamp_ns"] for row in accel], dtype=np.int64)
    omega = np.array([row["angular_velocity"] for row in gyro])
    force = np.array([row["linear_acceleration"] for row in accel])
    periods = rest_periods(gns, omega, ans, force)
    if not periods:
        raise ValueError(
            f"{dataset}: no verified IMU rest in {gyro_file.name}/{accel_file.name}; "
            "supply a same-recording gravity anchor or a verified world_frame.json"
        )
    supported = {
        f: item[0]
        for f, item in poses.items()
        if max(gns[0], ans[0]) <= item[0] <= min(gns[-1], ans[-1])
    }
    if not supported:
        raise ValueError(f"{dataset}: no localized frame is within both IMU timestamp ranges")
    frame, period = min(
        ((f, p) for f in supported for p in periods),
        key=lambda pair: (
            max(0, pair[1].start_ns - supported[pair[0]], supported[pair[0]] - pair[1].end_ns),
            supported[pair[0]],
        ),
    )
    stamp = supported[frame]
    a_mask = (ans >= period.start_ns) & (ans <= period.end_ns)
    g_mask = (gns >= period.start_ns) & (gns <= period.end_ns)
    if int(g_mask.sum()) < 4:
        raise ValueError(f"{gyro_file}: no gyro support within the verified rest window")
    down = -force[a_mask].mean(axis=0)
    magnitude = float(np.linalg.norm(down))
    if not 8.5 < magnitude < 11:
        raise ValueError(f"{accel_file}: invalid resting specific force {magnitude:g} m/s²")
    bias = omega[g_mask].mean(axis=0)
    relative = trapezoid_rotation(gns, omega - bias, period.middle_ns, float(stamp))
    gravity = IMU_TO_COLOR[:3, :3] @ relative.T @ (down / magnitude)
    return GravityAnchor(
        frame,
        stamp,
        gravity,
        {
            "source": "imu-rest with bias-corrected gyro transport",
            "rest_range_ns": [period.start_ns, period.end_ns],
            "rest_accel_samples": int(a_mask.sum()),
            "rest_gyro_samples": int(g_mask.sum()),
            "gyro_bias_rad_s": bias.tolist(),
            "rest_specific_force_magnitude_m_s2": magnitude,
            "extrinsic": "IMU_TO_COLOR rotation",
            "depends_on_rgbd": False,
            "gyro": str(gyro_file.resolve()),
            "accel": str(accel_file.resolve()),
        },
    )


def fitted_alignment_anchor(dataset: Path, alignment: Path, frame: int) -> GravityAnchor:
    """Transport a saved whole-sequence fit's gravity through its RGB-D pose chain."""
    note = alignment / "alignment.txt"
    fields = dict(line.split(": ", 1) for line in note.read_text().splitlines() if ": " in line)
    if fields["recording"] != dataset.name or fields["coordinate_frame"] != "color":
        raise ValueError(f"{note}: fitted gravity belongs to a different recording/basis")
    value = np.fromstring(fields["gravity_imu_m_s2"], sep=",")
    if value.shape != (3,) or not 8.5 < np.linalg.norm(value) < 11:
        raise ValueError(f"{note}: invalid fitted gravity")
    gravity = IMU_TO_COLOR[:3, :3] @ (value / np.linalg.norm(value))
    rgb = read_frames(dataset / "rgb_timestamps.csv")
    stamps = {item.index: item.global_timestamp_ns for item in rgb}
    current = rgb[0].index
    path = alignment / "aligned_pairs.csv"
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if current == frame:
                break
            a, b = int(row["frame_a"]), int(row["frame_b"])
            if (
                a != current
                or b != a + 1
                or row["visual_status"] != "ok"
                or (stamps[a], stamps[b]) != (int(row["t0_ns"]), int(row["t1_ns"]))
            ):
                raise ValueError(
                    f"{path}: missing verified adjacent fit-to-anchor pose at f{a}→f{b}"
                )
            gravity = (
                np.array([float(row[f"vo_{k}"]) for k in ROTATION_COLUMNS]).reshape(3, 3) @ gravity
            )
            current = b
    if current != frame:
        raise ValueError(f"{path}: does not reach anchor f{frame}")
    return GravityAnchor(
        frame,
        stamps[frame],
        gravity / np.linalg.norm(gravity),
        {
            "source": "rgbd_fitted_imu",
            "depends_on_rgbd": True,
            "fit_at_frame": rgb[0].index,
            "transport": "saved adjacent RGB-D poses",
            "fit_note": str(note.resolve()),
            "fit_pose_table": str(path.resolve()),
            "extrinsic": "IMU_TO_COLOR rotation",
        },
    )


def spatial_frame(kind: str) -> SpatialFrame:
    if kind == SIMULATION_FORMAT:
        return SpatialFrame.SIMULATION_WORLD
    if kind == RECORDED_FORMAT:
        return SpatialFrame.GRASSVIO_WORLD
    raise ValueError(f"unknown trajectory world frame {kind!r}")


def published_kind(folder: Path, rows: Sequence[Mapping[str, str]]) -> str | None:
    """Identify the canonical CSV contract independently of its filename."""
    kinds = {row.get("coordinate_frame", "") for row in rows}
    if not kinds & WORLD_FORMATS:
        return None
    if len(kinds) != 1 or any(not all(col in row for col in WORLD_COLUMNS) for row in rows):
        raise ValueError(f"{folder}: trajectory mixes coordinate contracts")
    kind = next(iter(kinds))
    path = folder / "world_frame.json"
    if json.loads(path.read_text())["format"] != kind:
        raise ValueError(f"{path}: coordinate format does not match the trajectory")
    return kind


def export_table(
    source: Path,
    destination: Path,
    transform: RigidTransform,
    metadata: dict[str, Any],
    *,
    series_column: str = "source",
    rotations: bool = False,
    rotation_basis: Mapping[str, np.ndarray | None] | None = None,
) -> dict[str, Any]:
    """Publish a shared-basis table, preserving unpositioned rows and scalar columns."""
    with source.open(newline="") as stream:
        table = list(csv.DictReader(stream))
    if not table or not all(n in table[0] for n in ("x_m", "y_m", "z_m", series_column)):
        raise ValueError(f"{source}: expected legacy camera positions and {series_column}")
    before: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    after: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    output: list[dict[str, Any]] = []
    for original in table:
        row = dict(original)
        series = row[series_column]
        row.setdefault("source", series)
        key = int(row["frame"]), int(row["timestamp_ns"])
        xyz = [row.pop(f"{axis}_m") for axis in "xyz"]
        try:
            point = np.array([float(value) for value in xyz])
        except ValueError:
            point = None
        if point is not None:
            if not np.isfinite(point).all():
                raise ValueError(f"{source}: non-finite position for {series} at {key}")
            if key in before.setdefault(series, {}):
                raise ValueError(f"{source}: duplicate frame and timestamp for {series} at {key}")
            world = transform.apply(point)
            before[series][key] = point
            after.setdefault(series, {})[key] = world
            xyz = world.tolist()
        row.update(zip(WORLD_COLUMNS, xyz, strict=True))
        row["coordinate_frame"] = metadata["format"]
        if rotations:
            raw = [row.pop(name) for name in ROTATION_COLUMNS]
            basis = (rotation_basis or {}).get(series, transform.rotation)
            attitude = (
                (basis @ np.array([float(v) for v in raw]).reshape(3, 3).T).flat
                if basis is not None and all(raw)
                else ("",) * len(raw)
            )
            row.update(zip(WORLD_ROTATION_COLUMNS, attitude, strict=True))
        output.append(row)
    validation = invariants(before, after)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    return validation


def export_odometry(
    dataset: Path,
    folder: Path,
    nodes: Sequence[TrajectoryNode],
    bridged: Sequence[bool],
    title: str,
    *,
    metadata_path: Path | None = None,
) -> tuple[tuple[float, float, float], str]:
    transform, metadata = source_frame(dataset, references(nodes), metadata_path)
    kind = str(metadata["format"])
    world_nodes: list[TrajectoryNode] = []
    for node in nodes:
        center = transform.apply(node.position)
        rotation_camera_from_world = node.rotation @ transform.rotation.T
        world_nodes.append(
            replace(
                node,
                position=center,
                rotation=rotation_camera_from_world,
                translation=-rotation_camera_from_world @ center,
            )
        )
    before = {(node.index, node.timestamp_ns): node.position for node in nodes}
    after = {(node.index, node.timestamp_ns): node.position for node in world_nodes}
    metadata["validation"] = invariants({"rgbd": before}, {"rgbd": after})
    metadata["source_trajectory"] = REFERENCE_POSES.as_posix()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "source",
                "frame",
                "timestamp_ns",
                *WORLD_COLUMNS,
                "source_frame",
                "coordinate_frame",
                *WORLD_ROTATION_COLUMNS,
            )
        )
        writer.writerows(
            (
                "rgbd",
                node.index,
                node.timestamp_ns,
                *node.position,
                "" if node.source_index is None else node.source_index,
                kind,
                *node.rotation.T.flat,
            )
            for node in world_nodes
        )
    (folder / "world_frame.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_trajectory_plot(
        folder / "trajectory.svg",
        world_nodes,
        bridged,
        title,
        frame=spatial_frame(kind),
    )
    x, y, z = world_nodes[-1].position
    return (float(x), float(y), float(z)), kind


def read_reference_poses(folder: Path) -> list[TrajectoryNode]:
    source = folder / REFERENCE_POSES
    if not source.is_file():
        source = folder / "trajectory.csv"
    result: list[TrajectoryNode] = []
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if not all(name in row for name in ROTATION_COLUMNS):
                raise ValueError(f"{source}: missing reference-camera rotations")
            r = np.array([float(row[key]) for key in ROTATION_COLUMNS]).reshape(3, 3)
            c = np.array([float(row[key]) for key in ("x_m", "y_m", "z_m")])
            result.append(
                TrajectoryNode(
                    int(row["frame"]),
                    int(row["timestamp_ns"]),
                    int(row["source_frame"]) if row["source_frame"] else None,
                    r,
                    -r @ c,
                    c,
                )
            )
    return result
