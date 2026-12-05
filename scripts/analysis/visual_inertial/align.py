"""Visual-inertial alignment shared by the motion and loop figures.

``align`` fits initial velocity, gravity, and the accelerometer and gyroscope
biases to the whole-sequence SIFT RGB-D poses, then re-integrates. Each IMU
relative pose is converted into the RGB camera frame with
``motion_imu_to_color`` once. A saved table is reused only when every adjacent
RGB pair matches ``(frame_a, frame_b, t0_ns, t1_ns)`` in order.

The plotted difference is agreement after that fit. Reliability scoring keeps
its own IMU reference and does not read this table.
"""

# OpenCV image reads are partially unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from channels.calibration import COLOR_TO_IMU
from channels.imu.alignment.fit import AlignParams, align, initial_guess, reintegrate
from channels.imu.io import load_imu_csv
from channels.rgbd.method.errors import FeatureError
from channels.rgbd.pose.pairs import adjacent_pose
from channels.rgbd.trajectory.odometry import camera_center, compose_pose, read_frames
from extract.frames import Frame
from extract.repo import repo_root
from extract.timestamps import load_stamp_table

ALIGNED_METHOD = "sift_rgbd_alignment"
ALIGNED_LEGEND = "IMU aligned to SIFT RGB-D"
INTEGRATION_VERSION = "trapezoid_so3_rest_init"
ALIGNED_NOTE = (
    "The fit estimates initial velocity, gravity, and accelerometer and gyroscope bias "
    "to the SIFT RGB-D poses of the whole recording, then re-integrates the strapdown. "
    "Each IMU relative pose is converted from the IMU frame into the RGB camera frame "
    "once. Pairs are matched by the RGB frame pair's start and end timestamps. "
    "A pair the gyroscope or accelerometer does not cover is left blank. "
    "The plotted gap is agreement after that alignment. "
    "Reliability experiments keep a separate IMU reference and do not use this fit."
)
PAIR_FIELDS = (
    "recording",
    "pair_index",
    "frame_a",
    "frame_b",
    "t0_ns",
    "t1_ns",
    "imu_status",
    "imu_reason",
    *(f"imu_r{row}{col}" for row in range(3) for col in range(3)),
    "imu_tx",
    "imu_ty",
    "imu_tz",
    "visual_status",
    "visual_reason",
    *(f"vo_r{row}{col}" for row in range(3) for col in range(3)),
    "vo_tx",
    "vo_ty",
    "vo_tz",
    "coordinate_frame",
    "extrinsic_applications",
    "integration",
)
CENTER_FIELDS = (
    "source",
    "frame",
    "timestamp_ns",
    "x_m",
    "y_m",
    "z_m",
    "coordinate_frame",
)


@dataclass(frozen=True)
class RelativeStep:
    frame_a: int
    frame_b: int
    t0_ns: int
    t1_ns: int
    rotation: np.ndarray | None
    translation: np.ndarray | None


@dataclass(frozen=True)
class ChainedCenter:
    frame: int
    timestamp_ns: int
    center_m: np.ndarray


@dataclass(frozen=True)
class ChainedPose:
    """One accumulated pose. ``center_m`` is ``-R.T @ t`` of that pose."""

    frame: int
    timestamp_ns: int
    rotation: np.ndarray
    translation: np.ndarray
    center_m: np.ndarray


@dataclass(frozen=True)
class PairMotion:
    pair_index: int
    frame_a: int
    frame_b: int
    t0_ns: int
    t1_ns: int
    imu_status: str
    imu_reason: str
    imu_rotation: np.ndarray | None
    imu_translation: np.ndarray | None
    visual_status: str
    visual_reason: str
    visual_rotation: np.ndarray | None
    visual_translation: np.ndarray | None


@dataclass(frozen=True)
class AlignmentTable:
    recording: str
    pairs: tuple[PairMotion, ...]
    directory: Path
    note: str

    def by_interval(self) -> dict[tuple[int, int], PairMotion]:
        return {(pair.t0_ns, pair.t1_ns): pair for pair in self.pairs}


def default_alignment_dir(recording: str) -> Path:
    repo = repo_root()
    return repo / "out" / "analysis" / "visual_inertial" / "alignment" / recording


def alignment_command(dataset: Path, out: Path | None = None) -> str:
    directory = out if out is not None else default_alignment_dir(dataset.name)
    return (
        ".venv/bin/python -m scripts.analysis.visual_inertial.align "
        f"--dataset {dataset} --out {directory}"
    )


def imu_pose_in_color(
    rotation: np.ndarray, translation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Express one IMU-frame relative pose in the RGB camera frame.

    This is the only extrinsic conversion applied to a saved pose.
    """
    from channels.calibration import motion_imu_to_color

    return motion_imu_to_color(rotation, translation)


def center_distance_mm(rotation: np.ndarray, translation: np.ndarray) -> float:
    """Length of the camera-center displacement, in millimetres."""
    center = camera_center(rotation, translation)
    return float(np.linalg.norm(center)) * 1000.0


def chain_poses(steps: Sequence[RelativeStep]) -> list[ChainedPose]:
    """Accumulate ``P_b = R_ba @ P_a + t_ba``.

    The first pose is the origin of ``steps[0].frame_a``. A missing pose, or a
    step that does not start at the previous frame, ends the chain. Later frames
    stay absent.
    """
    if not steps:
        return []
    first = steps[0]
    rotation = np.eye(3)
    translation = np.zeros(3)
    poses = [
        ChainedPose(
            first.frame_a,
            first.t0_ns,
            rotation.copy(),
            translation.copy(),
            np.zeros(3),
        )
    ]
    for step in steps:
        if step.frame_a != poses[-1].frame:
            break
        if step.rotation is None or step.translation is None:
            break
        rotation, translation = compose_pose(step.rotation, step.translation, rotation, translation)
        poses.append(
            ChainedPose(
                step.frame_b,
                step.t1_ns,
                rotation.copy(),
                translation.copy(),
                camera_center(rotation, translation),
            )
        )
    return poses


def chain_centers(steps: Sequence[RelativeStep]) -> list[ChainedCenter]:
    """Camera centers from :func:`chain_poses`."""
    return [
        ChainedCenter(pose.frame, pose.timestamp_ns, pose.center_m) for pose in chain_poses(steps)
    ]


def imu_chain(table: AlignmentTable) -> tuple[int, list[ChainedPose]]:
    """IMU poses from the first interval where SIFT and the aligned IMU both exist.

    The whole-sequence fit is already in ``table``. This only accumulates that
    table's IMU steps. The returned frame is the coordinate origin.
    """
    start = next(
        (
            pair
            for pair in table.pairs
            if pair.visual_rotation is not None and pair.imu_rotation is not None
        ),
        None,
    )
    if start is None:
        raise FeatureError(
            f"{table.recording} has no RGB interval where both SIFT and the aligned IMU "
            "have a pose."
        )
    suffix = tuple(pair for pair in table.pairs if pair.frame_a >= start.frame_a)
    poses = chain_poses(tuple(_imu_step(pair) for pair in suffix))
    if len(poses) < 2:
        raise FeatureError(
            f"{table.recording} cannot accumulate two camera centers from the aligned poses."
        )
    return start.frame_a, poses


def _intervals(frames: Sequence[Frame]) -> tuple[tuple[int, int, int, int], ...]:
    """Adjacent ``(frame_a, frame_b, t0_ns, t1_ns)`` in RGB order."""
    return tuple(
        (left.index, right.index, left.global_timestamp_ns, right.global_timestamp_ns)
        for left, right in zip(frames[:-1], frames[1:], strict=True)
    )


def _cached_visual(
    path: Path,
    frames: Sequence[Frame],
) -> list[tuple[str, str, np.ndarray | None, np.ndarray | None]] | None:
    """Return saved SIFT poses only when each current frame pair is in the table."""
    import csv

    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "vo_r00" not in rows[0]:
        return None
    by_pair: dict[tuple[int, int, int, int], dict[str, str]] = {}
    for row in rows:
        frame_a = row.get("frame_a", "")
        frame_b = row.get("frame_b", "")
        t0_ns = row.get("t0_ns", "")
        t1_ns = row.get("t1_ns", "")
        if not frame_a or not frame_b or not t0_ns or not t1_ns:
            return None
        by_pair[(int(frame_a), int(frame_b), int(t0_ns), int(t1_ns))] = row
    stored: list[tuple[str, str, np.ndarray | None, np.ndarray | None]] = []
    for left, right in zip(frames[:-1], frames[1:], strict=True):
        row = by_pair.get(
            (left.index, right.index, left.global_timestamp_ns, right.global_timestamp_ns)
        )
        if row is None:
            return None
        if row.get("visual_status") == "ok" and row.get("vo_r00"):
            rotation = np.array(
                [[float(row[f"vo_r{r}{c}"]) for c in range(3)] for r in range(3)],
                dtype=float,
            )
            translation = np.array(
                [float(row[f"vo_t{axis}"]) for axis in "xyz"],
                dtype=float,
            )
            stored.append(("ok", "", rotation, translation))
        else:
            stored.append(("missing", row.get("visual_reason", ""), None, None))
    return stored


def _integration_version(path: Path) -> str:
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        if rows.fieldnames is None or "integration" not in rows.fieldnames:
            return ""
        first = next(rows, None)
    if first is None:
        return ""
    return first.get("integration", "")


def ensure_alignment(dataset: Path, out: Path | None = None) -> AlignmentTable:
    """Load a cached alignment whose RGB intervals match, or fit this input.

    A different frame count or any different ``(frame_a, frame_b, t0_ns, t1_ns)``
    is fit again. When this input cannot be fit, the error names the missing
    files and the previous ``aligned_pairs.csv`` stays in place.
    """
    directory = out if out is not None else default_alignment_dir(dataset.name)
    csv_path = directory / "aligned_pairs.csv"
    frames = _input_frames(dataset, csv_path)
    cached = _matching_cache(csv_path, dataset.name, frames)
    if cached is not None:
        return cached
    missing = _missing_refit_files(dataset, frames)
    if missing:
        raise FeatureError(_refit_error(dataset, csv_path, frames, missing))
    directory.mkdir(parents=True, exist_ok=True)
    try:
        _write_alignment(dataset, directory)
    except FeatureError as exc:
        command = alignment_command(dataset, directory)
        raise FeatureError(f"{exc}{_unchanged(csv_path)} Run: {command}") from exc
    return load_alignment(csv_path)


def _input_frames(dataset: Path, csv_path: Path) -> tuple[Frame, ...]:
    try:
        return tuple(read_frames(dataset / "rgb_timestamps.csv"))
    except FeatureError as exc:
        raise FeatureError(f"{exc}{_unchanged(csv_path)}") from exc


def _unchanged(csv_path: Path) -> str:
    if csv_path.is_file():
        return f" {csv_path} was left unchanged."
    return ""


def _matching_cache(
    csv_path: Path,
    recording: str,
    frames: Sequence[Frame],
) -> AlignmentTable | None:
    if not csv_path.is_file() or _integration_version(csv_path) != INTEGRATION_VERSION:
        return None
    table = load_alignment(csv_path)
    cached = tuple((pair.frame_a, pair.frame_b, pair.t0_ns, pair.t1_ns) for pair in table.pairs)
    if table.recording == recording and cached and cached == _intervals(frames):
        return table
    return None


def _missing_refit_files(dataset: Path, frames: Sequence[Frame]) -> list[str]:
    missing: list[str] = []
    if len(frames) < 2:
        missing.append("at least two RGB frames")
    for name in ("gyro.csv", "accel.csv", "depth_timestamps.csv"):
        if not (dataset / name).is_file():
            missing.append(name)
    return missing


def _refit_error(
    dataset: Path,
    csv_path: Path,
    frames: Sequence[Frame],
    missing: list[str],
) -> str:
    mismatch = ""
    if csv_path.is_file() and _integration_version(csv_path) == INTEGRATION_VERSION:
        table = load_alignment(csv_path)
        cached = tuple((pair.frame_a, pair.frame_b, pair.t0_ns, pair.t1_ns) for pair in table.pairs)
        if table.recording == dataset.name and cached != _intervals(frames):
            mismatch = (
                f"{dataset.name} RGB intervals do not match {csv_path}. "
                "Each row must equal the input (frame_a, frame_b, t0_ns, t1_ns) in order. "
            )
    command = alignment_command(dataset, csv_path.parent)
    return (
        f"{mismatch}{dataset.name} cannot fit visual-inertial alignment again. "
        f"Missing {', '.join(missing)}.{_unchanged(csv_path)} Run: {command}"
    )


def load_alignment(path: Path) -> AlignmentTable:
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise FeatureError(f"{path} has no aligned pairs")
    pairs = tuple(_pair_from_row(row) for row in rows)
    note_path = path.parent / "alignment.txt"
    note = note_path.read_text(encoding="utf-8") if note_path.is_file() else ALIGNED_NOTE
    return AlignmentTable(rows[0]["recording"], pairs, path.parent, note)


def write_aligned_trajectory(dataset: Path, folder: Path) -> str:
    """Chain the shared color-frame poses into ``folder/aligned_centers.csv``.

    The alignment table stays in the shared alignment directory. ``folder`` receives
    the accumulated centers.
    """
    table = ensure_alignment(dataset)
    try:
        origin, inertial_poses = imu_chain(table)
    except FeatureError as exc:
        command = alignment_command(dataset)
        raise FeatureError(f"{exc} Run: {command}") from exc
    suffix = tuple(pair for pair in table.pairs if pair.frame_a >= origin)
    visual_poses = chain_poses(tuple(_visual_step(pair) for pair in suffix))
    visual = [ChainedCenter(pose.frame, pose.timestamp_ns, pose.center_m) for pose in visual_poses]
    inertial = [
        ChainedCenter(pose.frame, pose.timestamp_ns, pose.center_m) for pose in inertial_poses
    ]
    if len(visual) < 2:
        command = alignment_command(dataset)
        raise FeatureError(
            f"{dataset.name} cannot accumulate two camera centers from the aligned poses. "
            f"Run: {command}"
        )
    common = {item.frame for item in visual} & {item.frame for item in inertial}
    last = max(common)
    folder.mkdir(parents=True, exist_ok=True)
    from scripts.analysis.trajectory_world import export_table, source_frame

    reference = {
        pose.frame: (pose.timestamp_ns, pose.center_m, pose.rotation.T) for pose in visual_poses
    }
    sidecar = folder / "world_frame.json"
    transform, frame_meta = source_frame(dataset, reference, sidecar if sidecar.is_file() else None)
    internal = folder / "internal/aligned_centers_reference_camera.csv"
    internal.parent.mkdir(parents=True, exist_ok=True)
    _write_centers(internal, visual, inertial, origin)
    validation = export_table(internal, folder / "aligned_centers.csv", transform, frame_meta)
    metadata = json.loads(sidecar.read_text()) if sidecar.is_file() else frame_meta
    metadata["aligned_centers_export"] = {
        "source": internal.relative_to(folder).as_posix(),
        "source_to_world": transform.metadata(),
        "validation": validation,
    }
    sidecar.write_text(json.dumps(metadata, indent=2) + "\n")
    sentence = _distance_sentence(dataset.name, origin, last, visual, inertial, table)
    (folder / "aligned_summary.txt").write_text(sentence + "\n", encoding="utf-8")
    print(f"wrote {folder / 'aligned_centers.csv'}")
    return sentence


def _write_alignment(dataset: Path, directory: Path) -> None:
    import csv

    gyro_path = dataset / "gyro.csv"
    accel_path = dataset / "accel.csv"
    if not gyro_path.is_file() or not accel_path.is_file():
        raise FeatureError(f"{dataset.name} is missing gyro.csv or accel.csv.")
    frames = tuple(read_frames(dataset / "rgb_timestamps.csv"))
    if len(frames) < 2:
        raise FeatureError(f"{dataset.name} needs at least two RGB frames.")
    gyro = load_imu_csv(gyro_path, "gyro")
    accel = load_imu_csv(accel_path, "accel")
    g_ts = np.asarray([row["timestamp_ns"] for row in gyro], dtype=float)
    g_w = np.asarray([row["angular_velocity"] for row in gyro], dtype=float)
    a_ts = np.asarray([row["timestamp_ns"] for row in accel], dtype=float)
    a_f = np.asarray([row["linear_acceleration"] for row in accel], dtype=float)
    frame_stamps = np.asarray([frame.global_timestamp_ns for frame in frames], dtype=float)
    depth_rows = load_stamp_table(dataset / "depth_timestamps.csv")
    cached = _cached_visual(directory / "aligned_pairs.csv", frames)
    visual_rows: list[tuple[str, str, np.ndarray | None, np.ndarray | None]] = []
    visual_fit: list[tuple[int, np.ndarray, np.ndarray]] = []
    if cached is not None:
        print(
            f"reusing {len(cached)} SIFT poses from {directory / 'aligned_pairs.csv'}",
            flush=True,
        )
        stored = cached
    else:
        cache: dict[str, np.ndarray | None] = {}
        stored = []
        for index, (left, right) in enumerate(zip(frames[:-1], frames[1:], strict=True)):
            if index % 25 == 0:
                print(f"SIFT pose {index + 1}/{len(frames) - 1} on {dataset.name}", flush=True)
            posed = adjacent_pose(dataset, "sift", left, right, depth_rows, cache)
            stored.append(
                (
                    posed.status,
                    _visual_reason(posed.status),
                    posed.estimate.rotation,
                    posed.estimate.translation,
                )
            )
    for index, (left, right) in enumerate(zip(frames[:-1], frames[1:], strict=True)):
        status, reason, rotation, translation = stored[index]
        if (
            rotation is not None
            and translation is not None
            and _covers(g_ts, a_ts, left.global_timestamp_ns, right.global_timestamp_ns)
        ):
            visual_fit.append(
                (index, np.asarray(rotation, dtype=float), np.asarray(translation, dtype=float))
            )
        visual_rows.append((status, reason, rotation, translation))
    if not visual_fit:
        raise FeatureError(
            f"{dataset.name} has no SIFT RGB-D pose for visual-inertial alignment to fit."
        )
    first_index, first_r, first_t = visual_fit[0]
    duration = (frame_stamps[first_index + 1] - frame_stamps[first_index]) / 1e9
    if duration <= 0:
        raise FeatureError(f"{dataset.name} has a non-positive RGB interval.")
    # RGB-D pose: the camera centre moves by -R10^T t10 (``P1 = R10 P0 + t10``),
    # so that displacement over the interval is the initial velocity.
    v0_color = camera_center(first_r, first_t) / duration
    guess = initial_guess(
        g_ts,
        g_w,
        a_ts,
        a_f,
        COLOR_TO_IMU[:3, :3] @ v0_color,
        start_ns=float(frame_stamps[0]),
    )
    print(f"fitting visual-inertial alignment on {len(visual_fit)} SIFT poses", flush=True)
    params = align(g_ts, g_w, a_ts, a_f, frame_stamps, visual_fit, guess)
    integrated = reintegrate(
        g_ts,
        g_w,
        a_ts,
        a_f,
        frame_stamps,
        params.gravity,
        params.accel_bias,
        params.gyro_bias,
        params.initial_velocity,
    )
    csv_path = directory / "aligned_pairs.csv"
    partial = directory / "aligned_pairs.csv.partial"
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        for index, (left, right) in enumerate(zip(frames[:-1], frames[1:], strict=True)):
            status, reason, vo_r, vo_t = visual_rows[index]
            covered = _covers(g_ts, a_ts, left.global_timestamp_ns, right.global_timestamp_ns)
            imu_r: np.ndarray | None = None
            imu_t: np.ndarray | None = None
            imu_status = "missing"
            imu_reason = "gyro.csv and accel.csv do not both cover this RGB interval"
            if covered:
                imu_r, imu_t = imu_pose_in_color(*integrated[index])
                imu_status = "ok"
                imu_reason = ""
            writer.writerow(
                _row(
                    dataset.name,
                    index,
                    left.index,
                    right.index,
                    left.global_timestamp_ns,
                    right.global_timestamp_ns,
                    imu_status,
                    imu_reason,
                    imu_r,
                    imu_t,
                    "ok" if vo_r is not None and vo_t is not None else "missing",
                    "" if vo_r is not None and vo_t is not None else reason or status,
                    vo_r,
                    vo_t,
                )
            )
    partial.replace(csv_path)
    (directory / "alignment.txt").write_text(
        _note(dataset, directory, params),
        encoding="utf-8",
    )
    print(f"wrote {csv_path}")


def _covers(gyro_stamps: np.ndarray, accel_stamps: np.ndarray, t0_ns: int, t1_ns: int) -> bool:
    return (
        gyro_stamps.size >= 2
        and accel_stamps.size >= 2
        and float(gyro_stamps[0]) <= t0_ns
        and float(gyro_stamps[-1]) >= t1_ns
        and float(accel_stamps[0]) <= t0_ns
        and float(accel_stamps[-1]) >= t1_ns
    )


def _visual_reason(status: str) -> str:
    if status == "success":
        return ""
    if status == "depth_gap":
        return "no depth frame near this RGB timestamp"
    if status == "missing_depth":
        return "the depth image could not be read"
    return "SIFT RGB-D pose failed"


def _note(dataset: Path, directory: Path, params: AlignParams) -> str:
    gravity = ", ".join(f"{item:.6f}" for item in params.gravity)
    accel_bias = ", ".join(f"{item:.6f}" for item in params.accel_bias)
    gyro_bias = ", ".join(f"{item:.8f}" for item in params.gyro_bias)
    velocity = ", ".join(f"{item:.6f}" for item in params.initial_velocity)
    return (
        f"recording: {dataset.name}\n"
        "coordinate_frame: color\n"
        "extrinsic_applications: 1\n"
        f"integration: {INTEGRATION_VERSION}\n"
        f"legend: {ALIGNED_LEGEND}\n"
        f"gravity_imu_m_s2: {gravity}\n"
        f"accel_bias_m_s2: {accel_bias}\n"
        f"gyro_bias_rad_s: {gyro_bias}\n"
        f"initial_velocity_imu_m_s: {velocity}\n"
        f"command: {alignment_command(dataset, directory)}\n"
        f"{ALIGNED_NOTE}\n"
    )


def _row(
    recording: str,
    pair_index: int,
    frame_a: int,
    frame_b: int,
    t0_ns: int,
    t1_ns: int,
    imu_status: str,
    imu_reason: str,
    imu_r: np.ndarray | None,
    imu_t: np.ndarray | None,
    visual_status: str,
    visual_reason: str,
    vo_r: np.ndarray | None,
    vo_t: np.ndarray | None,
) -> dict[str, str]:
    row = {name: "" for name in PAIR_FIELDS}
    row.update(
        {
            "recording": recording,
            "pair_index": str(pair_index),
            "frame_a": str(frame_a),
            "frame_b": str(frame_b),
            "t0_ns": str(t0_ns),
            "t1_ns": str(t1_ns),
            "imu_status": imu_status,
            "imu_reason": imu_reason,
            "visual_status": visual_status,
            "visual_reason": visual_reason,
            "coordinate_frame": "color",
            "extrinsic_applications": "1",
            "integration": INTEGRATION_VERSION,
        }
    )
    _store_pose(row, "imu", imu_r, imu_t)
    _store_pose(row, "vo", vo_r, vo_t)
    return row


def _store_pose(
    row: dict[str, str],
    prefix: str,
    rotation: np.ndarray | None,
    translation: np.ndarray | None,
) -> None:
    if rotation is None or translation is None:
        return
    for r in range(3):
        for c in range(3):
            row[f"{prefix}_r{r}{c}"] = format(float(rotation[r, c]), ".16g")
    axes = "xyz"
    flat = np.asarray(translation, dtype=float).reshape(3)
    for index, axis in enumerate(axes):
        row[f"{prefix}_t{axis}"] = format(float(flat[index]), ".16g")


def _pair_from_row(row: dict[str, str]) -> PairMotion:
    imu_r, imu_t = _read_pose(row, "imu", row["imu_status"] == "ok")
    vo_r, vo_t = _read_pose(row, "vo", row["visual_status"] == "ok")
    return PairMotion(
        int(row["pair_index"]),
        int(row["frame_a"]),
        int(row["frame_b"]),
        int(row["t0_ns"]),
        int(row["t1_ns"]),
        row["imu_status"],
        row["imu_reason"],
        imu_r,
        imu_t,
        row["visual_status"],
        row["visual_reason"],
        vo_r,
        vo_t,
    )


def _read_pose(
    row: dict[str, str], prefix: str, present: bool
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not present:
        return None, None
    rotation = np.array(
        [[float(row[f"{prefix}_r{r}{c}"]) for c in range(3)] for r in range(3)],
        dtype=float,
    )
    translation = np.array([float(row[f"{prefix}_t{axis}"]) for axis in "xyz"], dtype=float)
    return rotation, translation


def _visual_step(pair: PairMotion) -> RelativeStep:
    return RelativeStep(
        pair.frame_a,
        pair.frame_b,
        pair.t0_ns,
        pair.t1_ns,
        pair.visual_rotation,
        pair.visual_translation,
    )


def _imu_step(pair: PairMotion) -> RelativeStep:
    return RelativeStep(
        pair.frame_a,
        pair.frame_b,
        pair.t0_ns,
        pair.t1_ns,
        pair.imu_rotation,
        pair.imu_translation,
    )


def _write_centers(
    path: Path,
    visual: Sequence[ChainedCenter],
    inertial: Sequence[ChainedCenter],
    coordinate_frame: int,
) -> None:
    import csv

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CENTER_FIELDS)
        writer.writeheader()
        for source, centers in (("rgbd", visual), ("imu", inertial)):
            for item in centers:
                writer.writerow(
                    {
                        "source": source,
                        "frame": str(item.frame),
                        "timestamp_ns": str(item.timestamp_ns),
                        "x_m": format(float(item.center_m[0]), ".16g"),
                        "y_m": format(float(item.center_m[1]), ".16g"),
                        "z_m": format(float(item.center_m[2]), ".16g"),
                        "coordinate_frame": str(coordinate_frame),
                    }
                )


def _distance_sentence(
    recording: str,
    start: int,
    last: int,
    visual: Sequence[ChainedCenter],
    inertial: Sequence[ChainedCenter],
    table: AlignmentTable,
) -> str:
    visual_last = _center_at(visual, last)
    imu_last = _center_at(inertial, last)
    visual_m = float(np.linalg.norm(visual_last))
    imu_m = float(np.linalg.norm(imu_last))
    gap_m = float(np.linalg.norm(visual_last - imu_last))
    end = table.pairs[-1].frame_b
    missing = ""
    if last != end:
        missing = f" Frame {end} is missing from one chain and is not drawn."
    return (
        f"{recording}: RGB-D and IMU camera centers are in the camera frame of frame {start}. "
        f"Last frame {last} from the start: RGB-D {visual_m:.4f} m, IMU {imu_m:.4f} m. "
        f"Distance between the trajectories at the last frame: {gap_m:.4f} m. "
        f"Legend: {ALIGNED_LEGEND}. {ALIGNED_NOTE}{missing}"
    )


def _center_at(centers: Sequence[ChainedCenter], frame: int) -> np.ndarray:
    found = next(item for item in centers if item.frame == frame)
    return np.asarray(found.center_m, dtype=float)


def main(argv: list[str] | None = None) -> int:
    """Fit one recording's visual-inertial alignment and write ``aligned_pairs.csv``."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description=(
            "Fit SIFT RGB-D poses to the IMU and write aligned_pairs.csv. "
            "A second run reuses that table when the integration version matches."
        )
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Extracted recording directory")
    parser.add_argument(
        "--out",
        type=Path,
        help="Alignment directory (default: out/analysis/visual_inertial/alignment/<recording>)",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    dataset = args.dataset
    out = args.out
    if not isinstance(dataset, Path) or (out is not None and not isinstance(out, Path)):
        print("error: invalid arguments", file=sys.stderr)
        return 1
    try:
        table = ensure_alignment(dataset, out)
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    csv_path = table.directory / "aligned_pairs.csv"
    print(f"wrote {csv_path}")
    print(f"Redraw without fitting: python -m scripts.plot.alignment --input {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
