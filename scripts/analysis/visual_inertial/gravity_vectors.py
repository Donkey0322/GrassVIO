# Third-party stubs type NumPy reductions as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Export camera-frame gravity directions at the requested frames.

This reads the saved dual-IMU manifest and the raw IMU timestamps. It does not
estimate a pose, refit the IMU, or rebuild the world trajectory.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from channels.calibration import IMU_TO_COLOR
from channels.imu.io import load_imu_csv
from channels.imu.strapdown import trapezoid_rotation
from channels.trajectory.gravity_frame import unit_vector


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export camera gravity directions")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frame", type=int, action="append", dest="frames")
    parser.add_argument("--assume-initial-rest", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        written = export_gravity_vectors(
            args.dataset,
            args.manifest,
            args.out,
            frames=args.frames,
            assume_initial_rest=bool(args.assume_initial_rest),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


def gravity_vector_records(
    *,
    recording: str,
    frame0_timestamp_ns: int,
    frame2_timestamp_ns: int,
    down_color: np.ndarray,
    first_gyro_timestamp_ns: int,
    first_accel_timestamp_ns: int,
    rest_start_s: float,
    rest_end_s: float,
    anchor_frame: int = 2,
    first_frame: int = 0,
    assume_initial_rest: bool = False,
) -> list[dict[str, str]]:
    """Camera-frame physical-down directions for the first RGB frame and frame 2.

    A frame is directly covered only when both IMU streams have started and the
    frame lies inside the detected rest window. Frame 0 before that window gets
    an unavailable row. A second row may repeat the frame-2 direction under an
    explicit initial-rest assumption; that row keeps ``direct_imu_coverage`` false.
    """
    direction = unit_vector(down_color)
    frame2_covered = _covered(
        frame2_timestamp_ns,
        frame0_timestamp_ns,
        first_gyro_timestamp_ns,
        first_accel_timestamp_ns,
        rest_start_s,
        rest_end_s,
    )
    frame0_covered = _covered(
        frame0_timestamp_ns,
        frame0_timestamp_ns,
        first_gyro_timestamp_ns,
        first_accel_timestamp_ns,
        rest_start_s,
        rest_end_s,
    )
    rows = [
        _record(
            recording=recording,
            frame=anchor_frame,
            timestamp_ns=frame2_timestamp_ns,
            direction=direction if frame2_covered else None,
            status="estimated_from_imu_rest" if frame2_covered else "unavailable",
            source="estimated_from_imu_rest" if frame2_covered else "outside_imu_rest",
            covered=frame2_covered,
            assumption="none",
            first_gyro_timestamp_ns=first_gyro_timestamp_ns,
            first_accel_timestamp_ns=first_accel_timestamp_ns,
            frame0_timestamp_ns=frame0_timestamp_ns,
            rest_start_s=rest_start_s,
            rest_end_s=rest_end_s,
            anchor_frame=anchor_frame,
        )
    ]
    if first_frame != anchor_frame:
        rows.append(
            _record(
                recording=recording,
                frame=first_frame,
                timestamp_ns=frame0_timestamp_ns,
                direction=None
                if first_frame == anchor_frame
                else (direction if frame0_covered else None),
                status="estimated_from_imu_rest" if frame0_covered else "unavailable",
                source="estimated_from_imu_rest" if frame0_covered else "no_direct_imu_sample",
                covered=frame0_covered,
                assumption="none",
                first_gyro_timestamp_ns=first_gyro_timestamp_ns,
                first_accel_timestamp_ns=first_accel_timestamp_ns,
                frame0_timestamp_ns=frame0_timestamp_ns,
                rest_start_s=rest_start_s,
                rest_end_s=rest_end_s,
                anchor_frame=anchor_frame,
            )
        )
    if assume_initial_rest and frame2_covered and not frame0_covered:
        rows.append(
            _record(
                recording=recording,
                frame=first_frame,
                timestamp_ns=frame0_timestamp_ns,
                direction=direction,
                status="estimated_from_initial_rest_assumption",
                source="estimated_from_initial_rest_assumption",
                covered=False,
                assumption="initial_rest_same_attitude",
                first_gyro_timestamp_ns=first_gyro_timestamp_ns,
                first_accel_timestamp_ns=first_accel_timestamp_ns,
                frame0_timestamp_ns=frame0_timestamp_ns,
                rest_start_s=rest_start_s,
                rest_end_s=rest_end_s,
                anchor_frame=anchor_frame,
            )
        )
    return rows


def export_gravity_vectors(
    dataset: Path,
    manifest_path: Path,
    destination: Path,
    *,
    frames: list[int] | None = None,
    assume_initial_rest: bool = False,
) -> list[Path]:
    """Write one gravity record for every requested frame."""
    if destination.name == "gravity_unit_vector.csv":
        raise ValueError("refusing to overwrite a fitted gravity_unit_vector.csv")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gravity = manifest["gravity"]
    if gravity.get("source") != "imu-rest" or gravity.get("depends_on_rgbd") is not False:
        raise ValueError("manifest gravity is not the raw IMU rest direction")
    anchor_frame = int(manifest["anchor_frame"])
    down = np.array(gravity["down_color"], dtype=np.float64)
    rotation = np.array(manifest["rotation_wc2"], dtype=np.float64)
    mapped = rotation @ unit_vector(down)
    if float(np.linalg.norm(mapped - np.array([0.0, 0.0, -1.0]))) > 1e-8:
        raise ValueError("the saved world rotation does not map the anchor down direction to -Z")
    rgb_frames = _frames(dataset / "rgb_timestamps.csv")
    if not rgb_frames:
        raise ValueError("the RGB timestamp table is empty")
    by_index = {frame["index"]: frame for frame in rgb_frames}
    origin_frame = rgb_frames[0]["index"]
    origin_timestamp = rgb_frames[0]["timestamp_ns"]
    if anchor_frame not in by_index:
        raise ValueError("the manifest anchor is missing from the RGB timestamp table")
    if int(by_index[anchor_frame]["timestamp_ns"]) != int(manifest["anchor_timestamp_ns"]):
        raise ValueError("the anchor timestamp does not match the saved manifest")
    requested = _requested_frames(frames, origin_frame, anchor_frame)
    missing = [frame for frame in requested if frame not in by_index]
    if missing:
        raise ValueError(f"requested frames are missing from the RGB timestamp table: {missing}")
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    if not gyro or not accel:
        raise ValueError("gyro or accelerometer samples are missing")
    rest_start, rest_end = gravity["selected_period_s_from_frame0"]
    gyro_stamps = np.array([row["timestamp_ns"] for row in gyro], dtype=np.float64)
    omega = np.array([row["angular_velocity"] for row in gyro], dtype=np.float64)
    accel_stamps = np.array([row["timestamp_ns"] for row in accel], dtype=np.float64)
    rows = [
        _frame_gravity(
            recording=str(manifest["recording"]),
            frame=frame,
            timestamp_ns=by_index[frame]["timestamp_ns"],
            anchor_frame=anchor_frame,
            anchor_timestamp_ns=by_index[anchor_frame]["timestamp_ns"],
            origin_timestamp_ns=origin_timestamp,
            down=down,
            gyro_stamps=gyro_stamps,
            omega=omega,
            accel_stamps=accel_stamps,
            rest_start_s=float(rest_start),
            rest_end_s=float(rest_end),
            assume_initial_rest=assume_initial_rest,
        )
        for frame in requested
    ]
    reply = _jinming_reply(rows, gravity, anchor_frame)
    note = _note(rows, gravity, reply, anchor_frame)
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "gravity_unit_vectors.csv"
    json_path = destination / "gravity_unit_vectors.json"
    note_path = destination / "gravity_note.md"
    payload = {
        "world_anchor_frame": anchor_frame,
        "world_transform": "existing_anchor_rotation",
        "trajectory_rebuilt": False,
        "records": rows,
        "jinming_reply": reply,
    }
    _write_text(csv_path, _csv_text(list(rows[0].keys()), rows))
    _write_text(json_path, json.dumps(payload, indent=2) + "\n")
    _write_text(note_path, note)
    return [csv_path, json_path, note_path]


def _covered(
    timestamp_ns: int,
    frame0_timestamp_ns: int,
    first_gyro_timestamp_ns: int,
    first_accel_timestamp_ns: int,
    rest_start_s: float,
    rest_end_s: float,
) -> bool:
    if timestamp_ns < first_gyro_timestamp_ns or timestamp_ns < first_accel_timestamp_ns:
        return False
    seconds = (timestamp_ns - frame0_timestamp_ns) / 1e9
    return rest_start_s <= seconds <= rest_end_s


def _record(
    *,
    recording: str,
    frame: int,
    timestamp_ns: int,
    direction: np.ndarray | None,
    status: str,
    source: str,
    covered: bool,
    assumption: str,
    first_gyro_timestamp_ns: int,
    first_accel_timestamp_ns: int,
    frame0_timestamp_ns: int,
    rest_start_s: float,
    rest_end_s: float,
    anchor_frame: int,
) -> dict[str, str]:
    if direction is None:
        components = ("", "", "")
        norm = ""
    else:
        values = unit_vector(direction)
        components = tuple(json.dumps(float(item)) for item in values)
        norm = json.dumps(float(np.linalg.norm(values)))
    gyro_delay_s = (first_gyro_timestamp_ns - frame0_timestamp_ns) / 1e9
    accel_delay_s = (first_accel_timestamp_ns - frame0_timestamp_ns) / 1e9
    return {
        "recording": recording,
        "frame": str(frame),
        "timestamp_ns": str(timestamp_ns),
        "coordinate_frame": f"rgb_camera_frame_{frame}",
        "gravity_unit_x": components[0],
        "gravity_unit_y": components[1],
        "gravity_unit_z": components[2],
        "sign_convention": "physical_down",
        "norm": norm,
        "source": source,
        "status": status,
        "direct_imu_coverage": "true" if covered else "false",
        "depends_on_rgbd": "false",
        "rest_window": f"{rest_start_s:.9f}..{rest_end_s:.9f} s from frame 0",
        "gyro_start_timestamp_ns": str(first_gyro_timestamp_ns),
        "accel_start_timestamp_ns": str(first_accel_timestamp_ns),
        "gyro_delay_from_frame0_s": f"{gyro_delay_s:.9f}",
        "accel_delay_from_frame0_s": f"{accel_delay_s:.9f}",
        "static_extension_assumption": assumption,
        "world_anchor_frame": str(anchor_frame),
        "world_transform": "existing_anchor_rotation",
    }


def _requested_frames(frames: list[int] | None, first: int, anchor: int) -> list[int]:
    if frames is None:
        raw = [first, anchor]
    else:
        raw = [int(frame) for frame in frames]
    ordered: list[int] = []
    for frame in raw:
        if frame not in ordered:
            ordered.append(frame)
    return ordered


def _frame_gravity(
    *,
    recording: str,
    frame: int,
    timestamp_ns: int,
    anchor_frame: int,
    anchor_timestamp_ns: int,
    origin_timestamp_ns: int,
    down: np.ndarray,
    gyro_stamps: np.ndarray,
    omega: np.ndarray,
    accel_stamps: np.ndarray,
    rest_start_s: float,
    rest_end_s: float,
    assume_initial_rest: bool,
) -> dict[str, str]:
    first_gyro = int(gyro_stamps[0])
    first_accel = int(accel_stamps[0])
    covered = _covered(
        timestamp_ns,
        origin_timestamp_ns,
        first_gyro,
        first_accel,
        rest_start_s,
        rest_end_s,
    )
    if frame == anchor_frame and covered:
        return _gravity_record(
            recording=recording,
            frame=frame,
            timestamp_ns=timestamp_ns,
            first_gyro=first_gyro,
            first_accel=first_accel,
            origin_timestamp_ns=origin_timestamp_ns,
            rest_start_s=rest_start_s,
            rest_end_s=rest_end_s,
            anchor_frame=anchor_frame,
            direction=down,
            status="estimated_from_imu_rest",
            source="estimated_from_imu_rest",
            covered=True,
            assumption="none",
        )
    if _inside_imu(timestamp_ns, gyro_stamps, accel_stamps):
        direction = _transport_down(down, anchor_timestamp_ns, timestamp_ns, gyro_stamps, omega)
        return _gravity_record(
            recording=recording,
            frame=frame,
            timestamp_ns=timestamp_ns,
            first_gyro=first_gyro,
            first_accel=first_accel,
            origin_timestamp_ns=origin_timestamp_ns,
            rest_start_s=rest_start_s,
            rest_end_s=rest_end_s,
            anchor_frame=anchor_frame,
            direction=direction,
            status="transported_from_anchor",
            source="transported_from_anchor",
            covered=True,
            assumption="none",
        )
    if assume_initial_rest and timestamp_ns < max(first_gyro, first_accel):
        return _gravity_record(
            recording=recording,
            frame=frame,
            timestamp_ns=timestamp_ns,
            first_gyro=first_gyro,
            first_accel=first_accel,
            origin_timestamp_ns=origin_timestamp_ns,
            rest_start_s=rest_start_s,
            rest_end_s=rest_end_s,
            anchor_frame=anchor_frame,
            direction=down,
            status="estimated_from_initial_rest_assumption",
            source="estimated_from_initial_rest_assumption",
            covered=False,
            assumption="initial_rest_same_attitude",
        )
    return _gravity_record(
        recording=recording,
        frame=frame,
        timestamp_ns=timestamp_ns,
        first_gyro=first_gyro,
        first_accel=first_accel,
        origin_timestamp_ns=origin_timestamp_ns,
        rest_start_s=rest_start_s,
        rest_end_s=rest_end_s,
        anchor_frame=anchor_frame,
        direction=None,
        status="unavailable",
        source="outside_imu_coverage",
        covered=False,
        assumption="none",
    )


def _gravity_record(
    *,
    recording: str,
    frame: int,
    timestamp_ns: int,
    first_gyro: int,
    first_accel: int,
    origin_timestamp_ns: int,
    rest_start_s: float,
    rest_end_s: float,
    anchor_frame: int,
    direction: np.ndarray | None,
    status: str,
    source: str,
    covered: bool,
    assumption: str,
) -> dict[str, str]:
    return _record(
        recording=recording,
        frame=frame,
        timestamp_ns=timestamp_ns,
        direction=direction,
        status=status,
        source=source,
        covered=covered,
        assumption=assumption,
        first_gyro_timestamp_ns=first_gyro,
        first_accel_timestamp_ns=first_accel,
        frame0_timestamp_ns=origin_timestamp_ns,
        rest_start_s=rest_start_s,
        rest_end_s=rest_end_s,
        anchor_frame=anchor_frame,
    )


def _inside_imu(timestamp_ns: int, gyro_stamps: np.ndarray, accel_stamps: np.ndarray) -> bool:
    return bool(
        gyro_stamps[0] <= timestamp_ns <= gyro_stamps[-1]
        and accel_stamps[0] <= timestamp_ns <= accel_stamps[-1]
    )


def _transport_down(
    down: np.ndarray,
    anchor_timestamp_ns: int,
    timestamp_ns: int,
    gyro_stamps: np.ndarray,
    omega: np.ndarray,
) -> np.ndarray:
    """Move the anchor color-frame down direction with the measured body rotation."""
    rotation = IMU_TO_COLOR[:3, :3]
    imu = rotation.T @ unit_vector(down)
    body = trapezoid_rotation(gyro_stamps, omega, float(anchor_timestamp_ns), float(timestamp_ns))
    return unit_vector(rotation @ (body.T @ imu))


def _jinming_reply(rows: list[dict[str, str]], gravity: dict[str, Any], anchor_frame: int) -> str:
    estimated = [row for row in rows if row["status"] == "estimated_from_imu_rest"]
    assumed = [row for row in rows if row["status"] == "estimated_from_initial_rest_assumption"]
    names = ", ".join(row["frame"] for row in rows)
    half = float(gravity["half_period_direction_deg"])
    carry = float(gravity["rest_midpoint_to_anchor_deg"])
    if not estimated and all(row["status"] == "unavailable" for row in rows):
        return (
            f"No camera-frame gravity direction was estimated. Requested frames {names} "
            "are unavailable: they have no IMU coverage and no rest-attitude assumption."
        )
    if estimated:
        anchor = estimated[0]
        vector = ", ".join(
            [anchor["gravity_unit_x"], anchor["gravity_unit_y"], anchor["gravity_unit_z"]]
        )
        text = (
            f"The physical downward unit direction at RGB frame {anchor['frame']} "
            f"(timestamp {anchor['timestamp_ns']}) is [{vector}]. "
            "It comes from the raw IMU rest interval and the IMU-to-color rotation. "
            f"The saved world rotation maps that anchor direction to [0, 0, -1]. "
            f"Rest-window halves differ by {half:.3f} deg and the rest midpoint moves "
            f"{carry:.3f} deg relative to anchor frame {anchor_frame}."
        )
    else:
        text = (
            f"Anchor frame {anchor_frame} is not in this output. Requested frames {names} "
            "use attitude transport from that anchor where IMU samples cover them."
        )
    if not assumed:
        return text
    assumed_frames = ", ".join(row["frame"] for row in assumed)
    return (
        text + f" Frames {assumed_frames} copy the anchor direction under the explicit "
        "initial-rest assumption. Their direct IMU coverage remains false."
    )


def _note(
    rows: list[dict[str, str]], gravity: dict[str, Any], reply: str, anchor_frame: int
) -> str:
    lines = [
        "# Camera-frame gravity unit vectors",
        "",
        "The unit vector is physical down, `g_c / ||g_c||`. It has no m/s^2 unit.",
        f"The world trajectory stays on anchor frame {anchor_frame} and its saved rotation.",
        "",
        "| frame | status | direct IMU coverage | assumption |",
        "| ---: | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['frame']} | {row['status']} | {row['direct_imu_coverage']} | "
            f"{row['static_extension_assumption']} |"
        )
    window = rows[0]["rest_window"] if rows else ""
    lines.extend(
        [
            "",
            f"Rest window: `{window}`.",
            f"Half-period direction change: `{gravity['half_period_direction_deg']}` deg.",
            (
                f"Rest midpoint to anchor frame {anchor_frame}: "
                f"`{gravity['rest_midpoint_to_anchor_deg']}` deg."
            ),
            "",
            "## Reply",
            "",
            reply,
            "",
        ]
    )
    return "\n".join(lines)


def _csv_text(header: list[str], rows: list[dict[str, str]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=header, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _write_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _frames(path: Path) -> list[dict[str, int]]:
    frames: list[dict[str, int]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            frames.append(
                {"index": int(row["index"]), "timestamp_ns": int(row["global_timestamp_ns"])}
            )
    return frames


if __name__ == "__main__":
    raise SystemExit(main())
