# Numpy's linalg overloads are not precise enough for these reductions.
# pyright: reportUnknownMemberType=false

"""Score saved RGB-D estimates against a known endpoint.

Position and rotation errors are read from the full-precision pose fields.
The default limits are engineering checks for the controlled static-plane
sequences, not a claim about real vegetation recordings.
"""

from __future__ import annotations

import math

import numpy as np

from channels.rgbd.pose.pnp import format_float64, rotation_angle_deg

DEFAULT_MAX_POSITION_ERROR_M = 0.005
DEFAULT_MAX_ROTATION_ERROR_DEG = 0.1
PAIR_SUCCESS = "geometric verification succeeded"


def position_error_m(estimated: np.ndarray, truth: np.ndarray) -> float:
    delta = np.asarray(estimated, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    return float(np.linalg.norm(delta))


def rotation_error_deg(estimated: np.ndarray, truth: np.ndarray) -> float:
    truth_m = np.asarray(truth, dtype=np.float64)
    return rotation_angle_deg(np.asarray(estimated, dtype=np.float64) @ truth_m.T)


def exit_code(failures: list[str]) -> int:
    return 0 if not failures else 1


def assess_route(
    name: str,
    *,
    frame_count: int,
    true_rotation: np.ndarray,
    true_center: np.ndarray,
    true_distance_m: float,
    true_rotation_deg: float,
    trajectory: list[dict[str, str]] | None,
    attempts: list[dict[str, str]] | None,
    direct: dict[str, str] | None,
    vo_code: int,
    pair_code: int,
    trajectory_problem: str | None = None,
    attempts_problem: str | None = None,
    direct_problem: str | None = None,
    max_position_error_m: float = DEFAULT_MAX_POSITION_ERROR_M,
    max_rotation_error_deg: float = DEFAULT_MAX_ROTATION_ERROR_DEG,
) -> tuple[dict[str, str], list[str]]:
    """Return one comparison row and the failures for this route."""
    failures: list[str] = []
    if vo_code != 0:
        failures.append(f"{name}: scripts.analysis.rgbd.trajectory.odometry exit status {vo_code}")
    if pair_code != 0:
        failures.append(
            f"{name}: scripts.analysis.rgbd.trajectory.revisit_pose exit status {pair_code}"
        )
    if trajectory_problem:
        failures.append(f"{name}: {trajectory_problem}")
    if attempts_problem:
        failures.append(f"{name}: {attempts_problem}")
    if direct_problem:
        failures.append(f"{name}: {direct_problem}")

    end = str(frame_count - 1)
    vo_center: np.ndarray | None = None
    vo_rotation: np.ndarray | None = None
    reached = False
    last_frame = ""
    if trajectory_problem is None:
        if not trajectory:
            failures.append(f"{name}: VO has no trajectory and does not reach the last frame {end}")
        else:
            last = trajectory[-1]
            last_frame = last.get("frame", "")
            reached = last_frame == end
            if not reached:
                shown = last_frame or "none"
                failures.append(
                    f"{name}: VO stops at frame {shown} and does not reach the last frame {end}"
                )
            try:
                vo_center, vo_rotation = _read_pose(last, "x_m", "y_m", "z_m")
            except ValueError as exc:
                failures.append(f"{name}: vo/trajectory.csv is malformed: {exc}")

    successes = ""
    attempt_count = ""
    stall = ""
    if attempts is not None and attempts_problem is None:
        attempt_count = str(len(attempts))
        successes = str(sum(1 for row in attempts if row.get("success") == "success"))
        failed = [row for row in attempts if row.get("success") != "success"]
        if failed:
            last_fail = failed[-1]
            stall = (
                f"{last_fail.get('source_frame', '')}->{last_fail.get('target_frame', '')}:"
                f"{last_fail.get('reason', '')}"
            )

    pair_center: np.ndarray | None = None
    pair_rotation: np.ndarray | None = None
    pair_ok = False
    status = "" if direct is None else direct.get("status", "")
    reason = "" if direct is None else direct.get("reason", "")
    if direct_problem is None:
        if not direct:
            failures.append(f"{name}: start-to-end registration failed with no result")
        elif status != PAIR_SUCCESS:
            detail = f"{status} {reason}".strip()
            failures.append(f"{name}: start-to-end registration failed ({detail})")
        else:
            try:
                pair_center, pair_rotation = _read_pose(
                    direct, "camera_center_x_m", "camera_center_y_m", "camera_center_z_m"
                )
            except ValueError as exc:
                failures.append(f"{name}: pair/result.csv is malformed: {exc}")
            else:
                pair_ok = True

    vo_position = None
    vo_angle = None
    if reached and vo_center is not None and vo_rotation is not None:
        vo_position = position_error_m(vo_center, true_center)
        vo_angle = rotation_error_deg(vo_rotation, true_rotation)
        failures.extend(
            _limit_failures(
                name,
                "stepwise VO",
                vo_position,
                vo_angle,
                max_position_error_m,
                max_rotation_error_deg,
            )
        )
    pair_position = None
    pair_angle = None
    if pair_ok and pair_center is not None and pair_rotation is not None:
        pair_position = position_error_m(pair_center, true_center)
        pair_angle = rotation_error_deg(pair_rotation, true_rotation)
        failures.extend(
            _limit_failures(
                name,
                "direct registration",
                pair_position,
                pair_angle,
                max_position_error_m,
                max_rotation_error_deg,
            )
        )

    row = {
        "route": name,
        "true_distance_m": format_float64(true_distance_m),
        "true_rotation_deg": format_float64(true_rotation_deg),
        "vo_exit": str(vo_code),
        "vo_attempts": attempt_count,
        "vo_successes": successes,
        "vo_last_frame": last_frame,
        "vo_reached_end": "yes" if reached else "no",
        "vo_distance_m": ""
        if vo_center is None
        else format_float64(float(np.linalg.norm(vo_center))),
        "vo_rotation_deg": ""
        if vo_rotation is None
        else format_float64(rotation_angle_deg(vo_rotation)),
        "vo_position_error_m": _show(vo_position),
        "vo_rotation_error_deg": _show(vo_angle),
        "vo_stall": stall,
        "pair_exit": str(pair_code),
        "pair_status": status,
        "pair_reason": reason,
        "pair_matches": "" if direct is None else direct.get("ratio_matches", ""),
        "pair_with_depth": "" if direct is None else direct.get("with_depth", ""),
        "pair_inliers": "" if direct is None else direct.get("inliers", ""),
        "pair_reprojection_px": "" if direct is None else direct.get("reprojection_px", ""),
        "pair_distance_m": ""
        if pair_center is None
        else format_float64(float(np.linalg.norm(pair_center))),
        "pair_rotation_deg": ""
        if pair_rotation is None
        else format_float64(rotation_angle_deg(pair_rotation)),
        "pair_position_error_m": _show(pair_position),
        "pair_rotation_error_deg": _show(pair_angle),
        "passed": "no" if failures else "yes",
    }
    return row, failures


def _limit_failures(
    name: str,
    kind: str,
    position_m: float,
    rotation_deg: float,
    max_position_error_m: float,
    max_rotation_error_deg: float,
) -> list[str]:
    if not math.isfinite(position_m) or not math.isfinite(rotation_deg):
        return [f"{name}: {kind} position or rotation error is not finite"]
    failures: list[str] = []
    if position_m > max_position_error_m:
        failures.append(
            f"{name}: {kind} position error {format_float64(position_m)} m "
            f"exceeds the limit {format_float64(max_position_error_m)} m"
        )
    if rotation_deg > max_rotation_error_deg:
        failures.append(
            f"{name}: {kind} rotation error {format_float64(rotation_deg)} deg "
            f"exceeds the limit {format_float64(max_rotation_error_deg)} deg"
        )
    return failures


def _read_pose(
    row: dict[str, str], x_key: str, y_key: str, z_key: str
) -> tuple[np.ndarray, np.ndarray]:
    keys = [x_key, y_key, z_key]
    keys.extend(f"r{r}{c}" for r in range(3) for c in range(3))
    missing = [key for key in keys if key not in row or row[key] == ""]
    if missing:
        raise ValueError("missing " + ", ".join(missing))
    try:
        center = np.array(
            [float(row[x_key]), float(row[y_key]), float(row[z_key])], dtype=np.float64
        )
        matrix = np.array(
            [[float(row[f"r{r}{c}"]) for c in range(3)] for r in range(3)],
            dtype=np.float64,
        )
    except ValueError as exc:
        raise ValueError(f"value cannot be read ({exc})") from exc
    return center, matrix


def _show(value: float | None) -> str:
    if value is None:
        return ""
    return format_float64(value)
