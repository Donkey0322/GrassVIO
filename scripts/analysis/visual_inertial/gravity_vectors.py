# Third-party stubs type NumPy reductions as Unknown.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Export camera-frame gravity directions for frame 0 and frame 2.

This reads the saved dual-IMU manifest and the raw IMU timestamps. It does not
estimate a pose, refit the IMU, or rebuild the world trajectory.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from channels.imu.io import load_imu_csv
from channels.trajectory.gravity_frame import unit_vector

ANCHOR_FRAME = 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export frame-0 and frame-2 gravity directions")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        written = export_gravity_vectors(args.dataset, args.manifest, args.out)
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
            frame=ANCHOR_FRAME,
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
        )
    ]
    rows.append(
        _record(
            recording=recording,
            frame=0,
            timestamp_ns=frame0_timestamp_ns,
            direction=direction if frame0_covered else None,
            status="estimated_from_imu_rest" if frame0_covered else "unavailable",
            source="estimated_from_imu_rest" if frame0_covered else "no_direct_imu_sample",
            covered=frame0_covered,
            assumption="none",
            first_gyro_timestamp_ns=first_gyro_timestamp_ns,
            first_accel_timestamp_ns=first_accel_timestamp_ns,
            frame0_timestamp_ns=frame0_timestamp_ns,
            rest_start_s=rest_start_s,
            rest_end_s=rest_end_s,
        )
    )
    if frame2_covered and not frame0_covered:
        rows.append(
            _record(
                recording=recording,
                frame=0,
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
            )
        )
    return rows


def export_gravity_vectors(dataset: Path, manifest_path: Path, destination: Path) -> list[Path]:
    """Write the frame-0 and frame-2 records beside the existing analysis."""
    if destination.name == "gravity_unit_vector.csv":
        raise ValueError("refusing to overwrite a fitted gravity_unit_vector.csv")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gravity = manifest["gravity"]
    if gravity.get("source") != "imu-rest" or gravity.get("depends_on_rgbd") is not False:
        raise ValueError("manifest gravity is not the raw IMU rest direction")
    if int(manifest["anchor_frame"]) != ANCHOR_FRAME:
        raise ValueError("the saved world frame is not anchored at frame 2")
    down = np.array(gravity["down_color"], dtype=np.float64)
    rotation = np.array(manifest["rotation_wc2"], dtype=np.float64)
    mapped = rotation @ unit_vector(down)
    if float(np.linalg.norm(mapped - np.array([0.0, 0.0, -1.0]))) > 1e-8:
        raise ValueError("the saved world rotation does not map frame-2 down to -Z")
    frames = _frames(dataset / "rgb_timestamps.csv")
    by_index = {frame["index"]: frame for frame in frames}
    gyro = load_imu_csv(dataset / "gyro.csv", "gyro")
    accel = load_imu_csv(dataset / "accel.csv", "accel")
    rest_start, rest_end = gravity["selected_period_s_from_frame0"]
    rows = gravity_vector_records(
        recording=str(manifest["recording"]),
        frame0_timestamp_ns=by_index[0]["timestamp_ns"],
        frame2_timestamp_ns=by_index[ANCHOR_FRAME]["timestamp_ns"],
        down_color=down,
        first_gyro_timestamp_ns=int(gyro[0]["timestamp_ns"]),
        first_accel_timestamp_ns=int(accel[0]["timestamp_ns"]),
        rest_start_s=float(rest_start),
        rest_end_s=float(rest_end),
    )
    if int(by_index[ANCHOR_FRAME]["timestamp_ns"]) != int(manifest["anchor_timestamp_ns"]):
        raise ValueError("frame 2 timestamp does not match the saved anchor")
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "gravity_unit_vectors.csv"
    json_path = destination / "gravity_unit_vectors.json"
    note_path = destination / "gravity_note.md"
    _write_csv(csv_path, list(rows[0].keys()), rows)
    reply = _jinming_reply(rows, gravity)
    payload = {
        "world_anchor_frame": ANCHOR_FRAME,
        "world_transform": "existing_frame_2_rotation",
        "trajectory_rebuilt": False,
        "records": rows,
        "jinming_reply": reply,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    note_path.write_text(_note(rows, gravity, reply), encoding="utf-8")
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
        "world_anchor_frame": str(ANCHOR_FRAME),
        "world_transform": "existing_frame_2_rotation",
    }


def _jinming_reply(rows: list[dict[str, str]], gravity: dict[str, Any]) -> str:
    anchor = next(
        row for row in rows if row["frame"] == "2" and row["status"] == "estimated_from_imu_rest"
    )
    first = next(row for row in rows if row["frame"] == "0")
    assumed = next(
        (row for row in rows if row["status"] == "estimated_from_initial_rest_assumption"),
        None,
    )
    vector = [anchor["gravity_unit_x"], anchor["gravity_unit_y"], anchor["gravity_unit_z"]]
    half = float(gravity["half_period_direction_deg"])
    carry = float(gravity["rest_midpoint_to_anchor_deg"])
    text = (
        f"g_hat_c2 at RGB frame {anchor['frame']} "
        f"(timestamp {anchor['timestamp_ns']}) is [{', '.join(vector)}]. "
        "It is the physical downward unit direction in that color-camera frame, "
        "estimated from the raw IMU rest interval and rotated by the IMU-to-color "
        "rotation only. It is not a world frame and does not set yaw. "
        f"The plotted trajectories map this direction to [0, 0, -1] at frame 2. "
        f"RGB frame 0 (timestamp {first['timestamp_ns']}) starts "
        f"{float(anchor['gyro_delay_from_frame0_s']) * 1e3:.3f} ms before the first gyro "
        f"sample and {float(anchor['accel_delay_from_frame0_s']) * 1e3:.3f} ms before "
        "the first accelerometer sample, so its direct IMU coverage is false and the "
        "strict result is unavailable. "
    )
    if assumed is None:
        return text
    return (
        text + "Under the assumption that attitude stayed at rest from frame 0 until that "
        "rest interval, the same direction is also listed for frame 0 with status "
        "estimated_from_initial_rest_assumption and direct_imu_coverage false. "
        f"The rest-window halves differ by {half:.3f} deg and the rest midpoint "
        f"moves {carry:.3f} deg relative to frame 2; that supports a short-interval "
        "approximation and does not prove the unmeasured gap was motionless."
    )


def _note(rows: list[dict[str, str]], gravity: dict[str, Any], reply: str) -> str:
    lines = [
        "# Camera-frame gravity unit vectors",
        "",
        "The unit vector is physical down, `g_c / ||g_c||`. It has no m/s^2 unit.",
        "The world trajectory stays on the existing frame-2 anchor and rotation.",
        "",
        "| frame | status | direct IMU coverage | assumption |",
        "| ---: | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['frame']} | {row['status']} | {row['direct_imu_coverage']} | "
            f"{row['static_extension_assumption']} |"
        )
    lines.extend(
        [
            "",
            f"Rest window: `{rows[0]['rest_window']}`.",
            f"Half-period direction change: `{gravity['half_period_direction_deg']}` deg.",
            f"Rest midpoint to frame 2: `{gravity['rest_midpoint_to_anchor_deg']}` deg.",
            "",
            "## Reply",
            "",
            reply,
            "",
        ]
    )
    return "\n".join(lines)


def _frames(path: Path) -> list[dict[str, int]]:
    frames: list[dict[str, int]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            frames.append(
                {"index": int(row["index"]), "timestamp_ns": int(row["global_timestamp_ns"])}
            )
    return frames


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
