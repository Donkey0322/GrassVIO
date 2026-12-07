#!/usr/bin/env python3
"""Export the public website dataset from local GrassVIO results.

Run from a checkout that still has report/, references/, and out/.
The site build reads only page/public afterward.

Writes relative repo paths and content hashes. Omits bag paths, device
serial numbers, and absolute filesystem paths.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
PAGE = REPO / "page"
PUBLIC = PAGE / "public"
sys.path.insert(0, str(REPO / "src"))

from channels.rgbd.pose.depth_alignment import align_depth_to_color  # noqa: E402

AXES = ("roll", "pitch", "yaw", "x", "y", "z")
METHODS = ("orb", "sift", "hog", "bfm")
ROTATION_AXES = {"roll", "pitch", "yaw"}
TRIALS = 450
PRIMARY = {
    "experimentId": "joint-8b97b9a71985",
    "recording": "20260926_102608b",
    "condition": "primary",
    "viewCount": 121,
    "policy": "sobol-0218",
    "seed": 11,
    "injectedFraction": 0.65,
    "offsetPx": 3,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def read_metric(metric: str, axis: str) -> list[dict[str, str]]:
    path = REPO / "report" / "data" / f"{metric}_{axis}.csv"
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def cell(text: str) -> float | None:
    if text is None or text.strip() == "":
        return None
    return float(text)


def count_from_fraction(value: float | None) -> int | None:
    if value is None:
        return None
    return int(round(value * TRIALS))


def export_descriptors() -> dict[str, object]:
    axes: dict[str, object] = {}
    long_rows: list[dict[str, object]] = []
    for axis in AXES:
        grouped: dict[str, dict[str, dict[str, float | None]]] = {}
        for metric in ("precision", "vo_success", "vo_rotation"):
            for row in read_metric(metric, axis):
                level = row["level"]
                grouped.setdefault(level, {})[metric] = {name: cell(row[name]) for name in METHODS}
        levels = []
        for level in sorted(grouped, key=float):
            precision = grouped[level]["precision"]
            success = grouped[level]["vo_success"]
            rotation = grouped[level]["vo_rotation"]
            counts = {name: count_from_fraction(success[name]) for name in METHODS}
            levels.append(
                {
                    "level": float(level),
                    "precision": precision,
                    "poseSuccess": success,
                    "poseSuccessCount": counts,
                    "rotationErrorDeg": rotation,
                }
            )
            for name in METHODS:
                long_rows.append(
                    {
                        "axis": axis,
                        "level": level,
                        "method": name,
                        "precision": precision[name],
                        "pose_success": success[name],
                        "pose_success_count": counts[name],
                        "pose_success_trials": TRIALS,
                        "rotation_error_deg": rotation[name],
                    }
                )
        axes[axis] = {
            "kind": "rotation" if axis in ROTATION_AXES else "translation",
            "unit": "deg" if axis in ROTATION_AXES else "m",
            "levels": levels,
        }

    payload = {
        "experimentId": "descriptor-one-axis",
        "recordingPool": "15 RealSense recordings, 30 frames each",
        "condition": "one-axis simulated warp of a real lawn frame; flat-lawn depth model",
        "methods": list(METHODS),
        "bfmOrder": 5,
        "trialsPerCell": TRIALS,
        "frameConvention": "each cell pools 15 recordings x 30 frames; the descriptor does not define the match",
        "metrics": {
            "precision": "raw correct-match fraction before Lowe ratio test and RANSAC",
            "poseSuccess": "fraction of trials that returned a PnP pose",
            "rotationErrorDeg": "median rotation error in degrees on trials that returned a pose",
        },
        "sources": [f"report/data/{metric}_{axis}.csv" for metric in ("precision", "vo_success", "vo_rotation") for axis in AXES],
        "report": "report/midterm.tex",
        "axes": axes,
    }
    check_descriptors(payload)
    out = PUBLIC / "data" / "descriptor-axes.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    csv_out = PUBLIC / "data" / "descriptor-axes.csv"
    with csv_out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(long_rows[0]))
        writer.writeheader()
        writer.writerows(long_rows)
    raw_dir = PUBLIC / "data" / "descriptor"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted((REPO / "report" / "data").glob("*.csv")):
        shutil.copy2(path, raw_dir / path.name)
    return payload


def level(payload: dict[str, object], axis: str, value: float) -> dict[str, object]:
    levels = payload["axes"][axis]["levels"]  # type: ignore[index]
    for row in levels:
        if float(row["level"]) == value:
            return row
    raise AssertionError(f"missing {axis} {value}")


def check_descriptors(payload: dict[str, object]) -> None:
    yaw = level(payload, "yaw", 20)
    zee = level(payload, "z", 0.2)
    bfm_yaw = yaw["precision"]["bfm"] * 100
    bfm_z = zee["precision"]["bfm"] * 100
    if round(bfm_yaw, 1) != 88.1:
        raise SystemExit(f"BFM yaw 20 precision {bfm_yaw} is not 88.1%")
    if yaw["poseSuccessCount"]["bfm"] != TRIALS:
        raise SystemExit("BFM yaw 20 pose success is not 450/450")
    if round(bfm_z, 1) != 30.6:
        raise SystemExit(f"BFM z 0.2 precision {bfm_z} is not 30.6%")
    if zee["poseSuccessCount"]["bfm"] != 359:
        raise SystemExit(f"BFM z 0.2 count {zee['poseSuccessCount']['bfm']} is not 359/450")
    if yaw["poseSuccessCount"]["hog"] != 1:
        raise SystemExit(f"HOG yaw 20 count {yaw['poseSuccessCount']['hog']} is not 1/450")
    if round(yaw["rotationErrorDeg"]["hog"], 2) != 1.38:
        raise SystemExit("HOG yaw 20 rotation error is not 1.38 deg")
    for axis in AXES:
        for row in payload["axes"][axis]["levels"]:  # type: ignore[index]
            if row["poseSuccessCount"]["sift"] != TRIALS:
                raise SystemExit(f"SIFT pose success is not 450/450 on {axis} {row['level']}")
            for name in METHODS:
                if row["poseSuccess"][name] is None and row["rotationErrorDeg"][name] is not None:
                    raise SystemExit(f"rotation error without a pose on {axis} {name}")


def blank(text: str) -> float | None:
    text = text.strip()
    return None if text == "" else float(text)


def export_wind() -> dict[str, object]:
    stage = REPO / "out/analysis/rgbd/reliability/joint_search/joint-8b97b9a71985/full"
    cases_path = stage / "cases.csv"
    frames_path = stage / "frames.csv"
    presentation = (
        REPO
        / "out/presentation/world_frame/joint/world_data"
        / PRIMARY["recording"]
        / "trajectory_simulation_world.csv"
    )
    sidecar = presentation.with_name("world_frame.json")
    truth_path = (
        REPO
        / "out/simulation/rgbd/reliability_loop/20260926_102608b_f000020_primary_none_s11_n121/truth/poses.csv"
    )
    demo_frames = REPO / "out/presentation/world_frame/joint/demo_frames"
    selected = []
    with cases_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                row["recording"] == PRIMARY["recording"]
                and row["condition"] == PRIMARY["condition"]
                and int(row["view_count"]) == PRIMARY["viewCount"]
                and row["method"] in {"unfiltered", "sobol-0218"}
                and row["prior_deg"] in {"0", "0.5", "1"}
            ):
                selected.append(row)
    frame_rows = []
    with frames_path.open(newline="") as handle:
        frame_rows.extend(
            row
            for row in csv.DictReader(handle)
            if row["recording"] == PRIMARY["recording"] and row["view_count"] == "121"
        )
    reached: dict[tuple[str, str], int] = {}
    for row in frame_rows:
        if (
            row["condition"] == PRIMARY["condition"]
            and row["method"] in {"unfiltered", "sobol-0218"}
            and row["reached"] == "yes"
        ):
            key = (row["prior_deg"], row["method"])
            reached[key] = reached.get(key, 0) + 1
    cards = []
    for row in selected:
        rmse_m = blank(row["position_rmse_m"])
        cards.append(
            {
                "priorDeg": float(row["prior_deg"]),
                "method": row["method"],
                "role": row["role"],
                "complete": row["complete"] == "yes",
                "reachedFrames": reached[(row["prior_deg"], row["method"])],
                "viewCount": PRIMARY["viewCount"],
                "positionRmseMm": None if rmse_m is None else rmse_m * 1000,
                "orientationRmsDeg": blank(row["orientation_rms_deg"]),
                "stoppedBeforeFirstPoseStep": row["complete"] != "yes",
            }
        )
    by_key = {(card["priorDeg"], card["method"]): card for card in cards}
    if round(by_key[(0.0, "unfiltered")]["positionRmseMm"], 1) != 468.6:
        raise SystemExit("unfiltered 0 deg RMSE is not 468.6 mm")
    if round(by_key[(0.0, "sobol-0218")]["positionRmseMm"], 2) != 0.59:
        raise SystemExit("filtered 0 deg RMSE is not 0.59 mm")
    for prior in (0.5, 1.0):
        filtered = by_key[(prior, "sobol-0218")]
        if filtered["complete"] or filtered["positionRmseMm"] is not None or filtered["reachedFrames"] != 1:
            raise SystemExit(f"filtered prior {prior} is not an f0 stop")
        if by_key[(prior, "unfiltered")]["reachedFrames"] != 121:
            raise SystemExit(f"unfiltered prior {prior} did not reach 121 frames")
    summary = {
        **PRIMARY,
        "coordinateFrame": "grassvio-simulation-world-frame-v1",
        "sources": [rel(cases_path), rel(frames_path)],
        "cards": cards,
    }
    (PUBLIC / "data" / "wind-primary.json").write_text(json.dumps(summary, indent=2) + "\n")
    replay = export_wind_replay(
        frame_rows,
        presentation,
        sidecar,
        truth_path,
        demo_frames,
        cards,
        [rel(cases_path), rel(frames_path)],
    )
    export_handheld()
    return replay


def _indexed(rows: list[dict[str, str]], **match: str) -> dict[int, dict[str, str]]:
    chosen: dict[int, dict[str, str]] = {}
    for row in rows:
        if all(row.get(key) == value for key, value in match.items()):
            chosen[int(row["frame"])] = row
    if set(chosen) != set(range(PRIMARY["viewCount"])):
        raise SystemExit(f"expected frames 0–120 for {match}")
    return chosen


def _xyz(row: dict[str, str] | None, reached: bool) -> dict[str, float | int | None]:
    frame = 0 if row is None else int(row["frame"])
    if not reached or row is None:
        return {"frame": frame, "x": None, "y": None, "z": None}
    return {
        "frame": frame,
        "x": float(row["world_x_m"]),
        "y": float(row["world_y_m"]),
        "z": float(row["world_z_m"]),
    }


def _series(
    rows: dict[int, dict[str, str]], *, check_clock: bool = False
) -> list[dict[str, float | int | None]]:
    points = []
    previous: str | None = None
    for frame in range(PRIMARY["viewCount"]):
        row = rows[frame]
        if check_clock:
            if "timestamp_ns" not in row:
                raise SystemExit("frames.csv is missing timestamp_ns")
            if previous is not None and int(row["timestamp_ns"]) - int(previous) != 33_333_333:
                raise SystemExit(f"experiment clock is not 30 Hz at frame {frame}")
            previous = row["timestamp_ns"]
        points.append(_xyz(row, row["reached"] == "yes"))
    return points


def _pad_domain(values: list[float]) -> tuple[float, float]:
    low = min(values)
    high = max(values)
    margin = 0.05 * (high - low) if high != low else 0.01
    return low - margin, high + margin


def export_wind_replay(
    frame_rows: list[dict[str, str]],
    presentation: Path,
    sidecar: Path,
    truth_path: Path,
    demo_frames: Path,
    cards: list[dict[str, object]],
    sources: list[str],
) -> dict[str, object]:
    primary = [row for row in frame_rows if row["condition"] == PRIMARY["condition"]]
    unfiltered = {
        prior: _series(
            _indexed(primary, method="unfiltered", prior_deg=prior, condition="primary"),
            check_clock=True,
        )
        for prior in ("0", "0.5", "1")
    }
    for prior in ("0.5", "1"):
        for frame in range(PRIMARY["viewCount"]):
            left = unfiltered["0"][frame]
            right = unfiltered[prior][frame]
            if left != right:
                raise SystemExit(f"unfiltered prior {prior} differs from 0° at frame {frame}")
    filtered = {
        prior: _series(
            _indexed(primary, method="sobol-0218", prior_deg=prior, condition="primary"),
            check_clock=True,
        )
        for prior in ("0", "0.5", "1")
    }
    for prior in ("0.5", "1"):
        if filtered[prior][0]["x"] is None or any(point["x"] is not None for point in filtered[prior][1:]):
            raise SystemExit(f"filtered prior {prior} is not a single start point")
        if filtered[prior][0]["z"] != 1.0:
            raise SystemExit(f"filtered prior {prior} does not start at the shared origin")
    with presentation.open(newline="") as handle:
        presented = list(csv.DictReader(handle))
    ground = _series(
        _indexed(presented, method="ground-truth", condition="reference", prior_deg="0", view_count="121")
    )
    presented_unfiltered = _series(
        _indexed(
            presented,
            method="unfiltered",
            condition="primary",
            prior_deg="0",
            recording=PRIMARY["recording"],
            view_count="121",
        )
    )
    for frame in range(PRIMARY["viewCount"]):
        if presented_unfiltered[frame] != unfiltered["0"][frame]:
            raise SystemExit(f"presentation unfiltered path differs at frame {frame}")
    with truth_path.open(newline="") as handle:
        truth = {int(row["frame"]): row for row in csv.DictReader(handle)}
    if set(truth) != set(range(PRIMARY["viewCount"])):
        raise SystemExit("renderer truth does not cover frames 0–120")
    for point in ground:
        frame = int(point["frame"])
        pose = truth[frame]
        for axis, column in (("x", "x_m"), ("y", "y_m"), ("z", "z_m")):
            if abs(float(point[axis]) - float(pose[column])) > 1e-6:
                raise SystemExit(f"ground truth disagrees with renderer poses at frame {frame} {axis}")
    pose_hash = sha256(truth_path)
    sidecar_json = json.loads(sidecar.read_text())
    if sidecar_json.get("source_pose_sha256") != pose_hash:
        raise SystemExit("world-frame sidecar pose hash does not match truth/poses.csv")
    if sidecar_json.get("format") != "grassvio-simulation-world-frame-v1":
        raise SystemExit("simulation world frame id changed")
    missing = [frame for frame in range(PRIMARY["viewCount"]) if not (demo_frames / f"frame_{frame:04d}.png").is_file()]
    if missing:
        raise SystemExit(f"published demo is missing frame images {missing[:5]}")
    xs = [float(point["x"]) for series in (ground, unfiltered["0"], *filtered.values()) for point in series if point["x"] is not None]
    ys = [float(point["y"]) for series in (ground, unfiltered["0"], *filtered.values()) for point in series if point["y"] is not None]
    x0, x1 = _pad_domain(xs)
    y0, y1 = _pad_domain(ys)
    span = max(x1 - x0, y1 - y0)
    domain = {
        "x": [(x0 + x1) / 2 - span / 2, (x0 + x1) / 2 + span / 2],
        "y": [(y0 + y1) / 2 - span / 2, (y0 + y1) / 2 + span / 2],
        "unit": "m",
    }
    payload: dict[str, object] = {
        **PRIMARY,
        "coordinateFrame": "grassvio-simulation-world-frame-v1",
        "positionUnit": "m",
        "frameConvention": "frames 0–120; timestamp_ns = frame * 33333333",
        "clocks": {
            "experimentHz": 30,
            "timestampStepNs": "33333333",
            "experimentSpanS": 4.0,
            "videoFps": 10,
            "videoFrames": 121,
            "videoDurationS": 12.1,
            "videoFrameEqualsExperimentFrame": True,
            "videoPriorDeg": 0,
            "videoSyncedToReplay": False,
        },
        "domain": domain,
        "sources": [
            *sources,
            rel(presentation),
            rel(sidecar),
            rel(truth_path),
            "out/presentation/world_frame/joint/simulation_demo.mp4",
            "out/presentation/world_frame/joint/demo_frames/",
            "out/presentation/world_frame/joint/simulation_trajectory.png",
        ],
        "poseTableSha256": pose_hash,
        "timestampsNs": [str(frame * 33_333_333) for frame in range(PRIMARY["viewCount"])],
        "groundTruth": ground,
        "unfiltered": unfiltered["0"],
        "unfilteredSharedAcrossPriors": True,
        "filtered": filtered,
        "cards": cards,
        "videoNote": (
            "simulation_demo.mp4 is the published 0° animation: one PNG per experiment frame, "
            "encoded at 10 fps. Experiment samples are 30 Hz. The clip does not depict the 0.5° or 1° prior, "
            "and it contains no per-frame retained/rejected match arrows, so the replay does not drive it."
        ),
    }
    out = PUBLIC / "data" / "wind-replay.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    csv_out = PUBLIC / "data" / "wind-replay.csv"
    with csv_out.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["frame", "timestamp_ns", "series", "prior_deg", "x_m", "y_m", "z_m"],
        )
        writer.writeheader()
        bundles = [("ground-truth", "", ground), ("unfiltered", "0", unfiltered["0"])]
        bundles.extend(("sobol-0218", prior, filtered[prior]) for prior in ("0", "0.5", "1"))
        for series, prior, points in bundles:
            for point in points:
                writer.writerow(
                    {
                        "frame": point["frame"],
                        "timestamp_ns": str(int(point["frame"]) * 33_333_333),
                        "series": series,
                        "prior_deg": prior,
                        "x_m": "" if point["x"] is None else point["x"],
                        "y_m": "" if point["y"] is None else point["y"],
                        "z_m": "" if point["z"] is None else point["z"],
                    }
                )
    return payload


def _bag_offset_s(recording: str, frame: int) -> float:
    path = REPO / "out" / "extract" / recording / "rgb_timestamps.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if int(rows[frame]["index"]) != frame:
        raise SystemExit(f"{recording} timestamp index does not match frame {frame}")
    return (int(rows[frame]["timestamp_ns"]) - int(rows[0]["timestamp_ns"])) / 1e9


def export_handheld() -> None:
    tex = (REPO / "report" / "reliability_model.tex").read_text()
    if "0.010$^\\circ$ & 0.012$^\\circ$ & 0.013$^\\circ$ & 0.010$^\\circ$" not in tex:
        raise SystemExit("handheld gyro table for 085224 was not found")
    if "0.008$^\\circ$ & 0.009$^\\circ$ & 0.010$^\\circ$ & 0.008$^\\circ$" not in tex:
        raise SystemExit("handheld gyro table for 085301 was not found")
    handheld = {
        "source": "report/reliability_model.tex",
        "reference": "gyroscope step rotation; no independent translation truth",
        "methods": ["off", "spatial", "residual", "random"],
        "unit": "deg",
        "segments": [
            {
                "recording": "20261106_085224",
                "frames": "95-209",
                "labels": "visible wind, stable light, reviewed",
                "medianStepRotationDeg": {"off": 0.010, "spatial": 0.012, "residual": 0.013, "random": 0.010},
                "tracking": "completed",
            },
            {
                "recording": "20261106_085301",
                "frames": "185-229",
                "labels": "visible wind, stable light, reviewed",
                "medianStepRotationDeg": {"off": 0.008, "spatial": 0.009, "residual": 0.010, "random": 0.008},
                "tracking": "completed",
            },
        ],
        "tripod": {
            "recording": "20261106_084741",
            "frames": "126-127",
            "point": "L03 leaf base",
            "movingPoints": 1,
            "staticPointsWithDepth": 10,
            "residualPx": {"L03": 7.170, "stillMedian": 0.097},
            "scores": {
                "L03": {"residualOnly": 0.167, "fusedTemporalNeutral": 0.476, "full": 0.319},
                "stillMedian": {"residualOnly": 0.976, "fusedTemporalNeutral": 0.898, "full": 0.898},
            },
        },
        "previewClock": "30 fps inspection video; frame N occupies [N/30, (N+1)/30) seconds",
        "metricNote": (
            "Median step-rotation discrepancy versus gyro, in degrees. "
            "Both handheld segments completed tracking. Spatial does not reduce the discrepancy. "
            "Gyro is the per-frame rotation reference. These walks have no independent translation truth."
        ),
        "jumps": _wind_jumps(),
    }
    (PUBLIC / "data" / "wind-handheld.json").write_text(json.dumps(handheld, indent=2) + "\n")


def _wind_jumps() -> list[dict[str, object]]:
    labels = REPO / "data" / "recording_labels" / "segments.csv"
    with labels.open(newline="") as handle:
        segments = list(csv.DictReader(handle))
    tripod = [
        row
        for row in segments
        if row["recording"] == "20261106_084741"
        and int(row["start_frame"]) <= 126 <= int(row["end_frame"])
    ]
    if len(tripod) != 1 or tripod[0]["wind"] != "visible_wind" or tripod[0]["review_state"] != "reviewed":
        raise SystemExit("L03 f126 is not inside one reviewed visible-wind segment")
    specs = [
        ("l03", "20261106_084741", 126, 127, "L03 leaf base", 415, "media/preview-20261106_084741.mp4", None),
        (
            "wind-085224",
            "20261106_085224",
            95,
            209,
            "Reviewed visible wind, stable light",
            524,
            "media/preview-20261106_085224.mp4",
            3.170,
        ),
        (
            "wind-085301",
            "20261106_085301",
            185,
            229,
            "Reviewed visible wind, stable light",
            432,
            "media/preview-20261106_085301.mp4",
            6.174,
        ),
    ]
    jumps = []
    for jump_id, recording, start, end, label, frames, preview, label_s in specs:
        offset = _bag_offset_s(recording, start)
        if label_s is not None and abs(offset - label_s) > 0.001:
            raise SystemExit(f"{recording} f{start} bag time {offset} disagrees with segments.csv {label_s}")
        timestamp_path = REPO / "out" / "extract" / recording / "rgb_timestamps.csv"
        with timestamp_path.open(newline="") as handle:
            count = sum(1 for _ in csv.DictReader(handle))
        if count != frames:
            raise SystemExit(f"{recording} timestamp rows {count} do not match {frames} preview frames")
        video_time = start / 30
        if not (video_time <= offset < (start + 1) / 30):
            raise SystemExit(f"{recording} f{start} bag time is outside its 30 fps preview frame")
        jumps.append(
            {
                "id": jump_id,
                "recording": recording,
                "startFrame": start,
                "endFrame": end,
                "label": label,
                "videoFps": 30,
                "videoFrames": frames,
                "videoTimeS": video_time,
                "recordingTimeS": round(offset, 6),
                "preview": preview,
                "source": f"out/extract/{recording}/rgb_timestamps.csv",
            }
        )
    return jumps


WALK = "20261119_073137"
WALK_FRAME = "grassvio-world-frame-v1"
SFM_ID = "sfm"
SIFT_ID = "sift_rgbd"
IMU_ID = "imu_fitted_to_sift_rgbd"
OPENVINS_COMMIT = "69488123ed9362dd44b6f28e7f4680abbff1442b"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _sample(row: dict[str, str], prefix: str = "") -> dict[str, object]:
    stamp = row[f"{prefix}timestamp_ns"]
    if not stamp.isdigit():
        raise SystemExit(f"timestamp is not an integer string: {stamp}")
    return {
        "frame": int(row[f"{prefix}frame"]),
        "timestampNs": stamp,
        "x": float(row[f"{prefix}world_x_m"]),
        "y": float(row[f"{prefix}world_y_m"]),
        "z": float(row[f"{prefix}world_z_m"]),
    }


def _close(left: float, right: float, label: str) -> None:
    if abs(left - right) > 1e-9:
        raise SystemExit(f"{label} differs: {left} vs {right}")


def _require_sidecar(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text())
    reference = payload["reference"]
    if (
        payload.get("format") != WALK_FRAME
        or payload.get("recording") != WALK
        or payload.get("position_unit") != "m"
        or reference.get("frame") != 2
        or reference.get("timestamp_ns") != 1795091497419595703
    ):
        raise SystemExit(f"{rel(path)} is not the checked {WALK_FRAME} sidecar")
    return payload


def _walk_samples() -> dict[str, list[dict[str, object]]]:
    world = REPO / "out/analysis/sfm" / WALK / "world"
    presentation = REPO / "out/presentation/world_frame" / WALK
    summary = json.loads((world / "comparison_summary.json").read_text())
    sfm_side = _require_sidecar(world / "world_frame.json")
    pose_side = _require_sidecar(presentation / "world_frame.json")
    if summary.get("recording") != WALK or summary.get("coordinate_frame") != WALK_FRAME:
        raise SystemExit("comparison summary is not the 073137 world-frame case")
    if summary.get("anchor_frame") != 2 or str(summary.get("anchor_timestamp_ns")) != "1795091497419595703":
        raise SystemExit("walk anchor is not f2")
    if summary.get("anchor_excluded_from_differences") is not True:
        raise SystemExit("anchor is not excluded from differences")
    if summary.get("scored_sample_count") != 36 or summary.get("common_sample_count") != 37:
        raise SystemExit("scored sample count is not 36")
    if summary["methods"]["sfm"]["count"] != 38:
        raise SystemExit("SfM view count is not 38")
    if summary["methods"][SIFT_ID]["count"] != 899 or summary["methods"][IMU_ID]["count"] != 899:
        raise SystemExit("SIFT or assisted IMU count is not 899")
    if pose_side["validation"]["series"][SIFT_ID]["count"] != 899:
        raise SystemExit("presentation sidecar SIFT count is not 899")
    if pose_side["validation"]["series"][IMU_ID]["count"] != 899:
        raise SystemExit("presentation sidecar assisted IMU count is not 899")
    if sfm_side["validation"]["series"]["sfm"]["count"] != 38:
        raise SystemExit("SfM sidecar count is not 38")
    convention = pose_side.get("world_convention")
    if not isinstance(convention, dict) or convention.get("axes") != "x heading, y left, z up; right-handed":
        raise SystemExit("presentation world axes changed")

    sfm_rows = _read_csv(world / "sfm_world.csv")
    if [row["source"] for row in sfm_rows].count(SFM_ID) != 38:
        raise SystemExit("sfm_world.csv does not have 38 SfM rows")
    sfm = [_sample(row) for row in sfm_rows]
    if any(row["coordinate_frame"] != WALK_FRAME for row in sfm_rows):
        raise SystemExit("SfM coordinate frame drifted")
    sfm_frames = [int(point["frame"]) for point in sfm]
    if sfm_frames != summary["methods"]["sfm"]["frames"]:
        raise SystemExit("SfM frames do not match comparison_summary")
    gaps = list(zip(sfm_frames, sfm_frames[1:]))
    if gaps != [tuple(pair) for pair in summary["methods"]["sfm"]["gaps"]]:
        raise SystemExit("SfM gaps do not match comparison_summary")
    if any(right == left + 1 for left, right in gaps):
        raise SystemExit("this SfM export has an adjacent frame pair")

    pose_rows = _read_csv(presentation / "trajectory_grassvio_world.csv")
    sources = {row["source"] for row in pose_rows}
    if sources != {"imu_initial_v0", SIFT_ID, IMU_ID}:
        raise SystemExit(f"unexpected trajectory sources: {sorted(sources)}")
    series = {
        name: [_sample(row) for row in pose_rows if row["source"] == name]
        for name in (SIFT_ID, IMU_ID)
    }
    for name, points in series.items():
        if len(points) != 899 or [point["frame"] for point in points] != list(range(2, 901)):
            raise SystemExit(f"{name} is not frames 2–900")
        if any(row["coordinate_frame"] != WALK_FRAME or row["position_meaning"] != "color_camera_center" for row in pose_rows if row["source"] == name):
            raise SystemExit(f"{name} position meaning drifted")
        stamps = [str(point["timestampNs"]) for point in points]
        if stamps != sorted(stamps) or len(set(stamps)) != 899:
            raise SystemExit(f"{name} timestamps are not strictly increasing")
    if [point["timestampNs"] for point in series[SIFT_ID]] != [point["timestampNs"] for point in series[IMU_ID]]:
        raise SystemExit("SIFT and assisted IMU timestamps differ")

    common = _read_csv(world / "common_samples.csv")
    if len(common) != 37 or sum(row["role"] == "alignment" for row in common) != 1:
        raise SystemExit("common_samples.csv is not 1 alignment row plus scored rows")
    if sum(row["role"] == "scored" for row in common) != 36:
        raise SystemExit("common_samples.csv does not have 36 scored rows")
    scored_frames = [int(row["frame"]) for row in common if row["role"] == "scored"]
    if scored_frames != summary["scored_frames"] or 2 in scored_frames or 0 in scored_frames:
        raise SystemExit("scored frames do not exclude the anchor")
    by_frame = {name: {int(point["frame"]): point for point in points} for name, points in {"sfm": sfm, **series}.items()}
    for row in common:
        if row["coordinate_frame"] != WALK_FRAME:
            raise SystemExit("common sample coordinate frame drifted")
        frame = int(row["frame"])
        for name, prefix in ((SFM_ID, "sfm_"), (SIFT_ID, "sift_rgbd_"), (IMU_ID, "imu_fitted_to_sift_rgbd_")):
            point = by_frame[name][frame]
            if point["timestampNs"] != row["timestamp_ns"]:
                raise SystemExit(f"{name} f{frame} timestamp does not match common_samples")
            for axis, column in (("x", "world_x_m"), ("y", "world_y_m"), ("z", "world_z_m")):
                _close(float(point[axis]), float(row[f"{prefix}{column}"]), f"{name} f{frame} {axis}")
    anchor = [0.0, 0.0, 0.45454833222240476]
    for value, expected in zip(summary["anchor_camera_center_m"], anchor, strict=True):
        _close(float(value), expected, "anchor center")
    for name in (SFM_ID, SIFT_ID, IMU_ID):
        point = by_frame[name][2]
        if point["timestampNs"] != "1795091497419595703":
            raise SystemExit(f"{name} anchor timestamp drifted")
        for axis, expected in zip(("x", "y", "z"), anchor, strict=True):
            _close(float(point[axis]), expected, f"{name} anchor {axis}")

    agreement = []
    pairs = (
        ("SfM / SIFT RGB-D", "SfM (sparse) / SIFT RGB-D", SFM_ID, SIFT_ID),
        ("SfM / RGB-D-assisted IMU", "SfM (sparse) / IMU (RGB-D assisted)", SFM_ID, IMU_ID),
        ("SIFT RGB-D / RGB-D-assisted IMU", "SIFT RGB-D / IMU (RGB-D assisted)", SIFT_ID, IMU_ID),
    )
    for label, key, left_name, right_name in pairs:
        distances = []
        for frame in scored_frames:
            left = by_frame[left_name][frame]
            right = by_frame[right_name][frame]
            distances.append(math.sqrt(sum((float(left[axis]) - float(right[axis])) ** 2 for axis in ("x", "y", "z"))))
        value = math.sqrt(sum(item * item for item in distances) / len(distances))
        published = float(summary["position_differences_m"][key]["rmse_m"])
        _close(value, published, label)
        if summary["position_differences_m"][key]["count"] != 36:
            raise SystemExit(f"{label} is not scored on 36 samples")
        agreement.append({"pair": label, "count": 36, "rmseM": value})
    return {"sfm": sfm, SIFT_ID: series[SIFT_ID], IMU_ID: series[IMU_ID], "agreement": agreement, "summary": summary}


def _equal_domain(points: list[dict[str, object]]) -> dict[str, object]:
    xs = [float(point["x"]) for point in points]
    ys = [float(point["y"]) for point in points]
    x0, x1 = _pad_domain(xs)
    y0, y1 = _pad_domain(ys)
    span = max(x1 - x0, y1 - y0)
    domain = {
        "x": [(x0 + x1) / 2 - span / 2, (x0 + x1) / 2 + span / 2],
        "y": [(y0 + y1) / 2 - span / 2, (y0 + y1) / 2 + span / 2],
        "unit": "m",
    }
    if abs((domain["x"][1] - domain["x"][0]) - (domain["y"][1] - domain["y"][0])) > 1e-9:
        raise SystemExit("XY domain spans differ")
    return domain


def _component_domain(points: list[dict[str, object]], axis: str) -> list[float]:
    low, high = _pad_domain([float(point[axis]) for point in points])
    return [low, high]


def export_trajectory() -> dict[str, object]:
    world = REPO / "out/analysis/sfm" / WALK / "world"
    presentation = REPO / "out/presentation/world_frame" / WALK
    summary_path = world / "comparison_summary.json"
    checked = _walk_samples()
    summary = checked["summary"]
    samples = {SFM_ID: checked["sfm"], SIFT_ID: checked[SIFT_ID], IMU_ID: checked[IMU_ID]}
    orb_rows = []
    orb_path = REPO / "out/analysis/orbslam3/baseline_summary.csv"
    with orb_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["recording"].startswith("2026"):
                orb_rows.append(
                    {
                        "recording": row["recording"],
                        "segment": row["segment"],
                        "sourceRgb": int(row["source_rgb"]),
                        "ok": int(row["ok"]),
                        "lost": int(row["lost"]),
                        "okOverSourceRgb": float(row["ok_over_source_rgb"]),
                    }
                )
    coverage = {(row["recording"], row["segment"]): row for row in orb_rows}
    walk_coverage = coverage[(WALK, "all")]
    hand_coverage = coverage[("20261106_085224", "all")]
    if (walk_coverage["ok"], walk_coverage["sourceRgb"], walk_coverage["lost"]) != (901, 901, 0):
        raise SystemExit("ORB-SLAM3 073137 coverage is not 901/901")
    if (hand_coverage["ok"], hand_coverage["sourceRgb"], hand_coverage["lost"]) != (524, 524, 0):
        raise SystemExit("ORB-SLAM3 085224 coverage is not 524/524")
    segment_rgb = sum(row["sourceRgb"] for row in orb_rows if row["recording"] == "20261106_085224" and row["segment"] != "all")
    if segment_rgb != 524:
        raise SystemExit("085224 segment rows do not sum to 524")
    dockerfile = (REPO / "integrations/openvins/Dockerfile").read_text()
    readme = (REPO / "integrations/openvins/README.md").read_text()
    if f"ARG OPENVINS_COMMIT={OPENVINS_COMMIT}" not in dockerfile or "https://github.com/rpng/open_vins.git" not in dockerfile:
        raise SystemExit("OpenVINS pin does not match the Dockerfile")
    if "does not yet feed `R_i` into the" not in readme or "20260926_102706d" not in readme:
        raise SystemExit("OpenVINS README no longer matches the cited integration")
    catalog = (
        {
            "id": SFM_ID,
            "label": "SfM",
            "color": "#1665a3",
            "dash": "0",
            "count": 38,
            "samples": samples[SFM_ID],
        },
        {
            "id": SIFT_ID,
            "label": "SIFT RGB-D",
            "color": "#ea580c",
            "dash": "0",
            "count": 899,
            "samples": samples[SIFT_ID],
        },
        {
            "id": IMU_ID,
            "label": "RGB-D-assisted IMU",
            "color": "#2563eb",
            "dash": "5 4",
            "count": 899,
            "samples": samples[IMU_ID],
        },
    )
    flat = [point for item in catalog for point in item["samples"]]
    series_payload = {
        "recording": WALK,
        "coordinateFrame": WALK_FRAME,
        "positionUnit": "m",
        "positionMeaning": "color camera center",
        "worldAxes": "x heading, y left, z up; right-handed",
        "anchorFrame": 2,
        "anchorTimestampNs": "1795091497419595703",
        "anchorExcludedFromDifferences": True,
        "scoredSharedSamples": 36,
        "gapPolicy": (
            "Rows are the original samples. A missing frame is omitted, not stored as zero. "
            "Draw a segment only when two samples of the same method have consecutive frame numbers."
        ),
        "domain": _equal_domain(flat),
        "components": {axis: _component_domain(flat, axis) for axis in ("x", "y", "z")},
        "frameDomain": [0, 900],
        "series": list(catalog),
        "agreementM": checked["agreement"],
        "sources": [
            rel(world / "sfm_world.csv"),
            rel(presentation / "trajectory_grassvio_world.csv"),
            rel(world / "common_samples.csv"),
            rel(world / "comparison_summary.json"),
            rel(world / "world_frame.json"),
            rel(presentation / "world_frame.json"),
        ],
        "sha256": {
            "sfmWorld": sha256(world / "sfm_world.csv"),
            "trajectory": sha256(presentation / "trajectory_grassvio_world.csv"),
            "commonSamples": sha256(world / "common_samples.csv"),
        },
    }
    series_path = PUBLIC / "data" / "trajectory-series-20261119.json"
    series_path.write_text(json.dumps(series_payload, indent=2) + "\n")
    csv_path = PUBLIC / "data" / "trajectory-series-20261119.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["frame", "timestamp_ns", "series", "x_m", "y_m", "z_m"],
        )
        writer.writeheader()
        for item in catalog:
            for point in item["samples"]:
                writer.writerow(
                    {
                        "frame": point["frame"],
                        "timestamp_ns": point["timestampNs"],
                        "series": item["id"],
                        "x_m": point["x"],
                        "y_m": point["y"],
                        "z_m": point["z"],
                    }
                )
    payload = {
        "experimentId": "sfm-world-20261119_073137",
        "recording": summary["recording"],
        "coordinateFrame": summary["coordinate_frame"],
        "anchorFrame": summary["anchor_frame"],
        "anchorTimestampNs": str(summary["anchor_timestamp_ns"]),
        "anchorExcludedFromDifferences": summary["anchor_excluded_from_differences"],
        "alignmentMode": summary["alignment_mode"],
        "coverageNote": summary["coverage_note"],
        "counts": {name: summary["methods"][name]["count"] for name in summary["methods"]},
        "scoredSharedSamples": 36,
        "imuSeries": IMU_ID,
        "imuLabel": "RGB-D-assisted IMU",
        "seriesFile": "data/trajectory-series-20261119.json",
        "seriesCsv": "data/trajectory-series-20261119.csv",
        "positionAgreementM": checked["agreement"],
        "metricScale": {
            "status": "estimated",
            "source": summary["scale"]["source"],
            "coefficientMPerUnit": summary["scale"]["coefficient_m_per_unit"],
            "appliedAgain": summary["scale"]["applied_again"],
        },
        "openvins": {
            "role": "Separate adapter and replay. Not a curve on this recording.",
            "readme": "integrations/openvins/README.md",
            "upstream": "https://github.com/rpng/open_vins",
            "upstreamCommit": OPENVINS_COMMIT,
            "exampleRecording": "20260926_102706d",
        },
        "sources": [
            rel(summary_path),
            "out/analysis/sfm/20261119_073137/world/summary.md",
            rel(world / "sfm_world.csv"),
            rel(presentation / "trajectory_grassvio_world.csv"),
            rel(orb_path),
            "integrations/openvins/README.md",
            "integrations/openvins/Dockerfile",
        ],
        "orbslam3": orb_rows,
    }
    if payload["metricScale"]["source"] != "first_frame_registered_depth_only" or payload["metricScale"]["appliedAgain"] is not False:
        raise SystemExit("metric scale provenance changed")
    if payload["counts"] != {"sfm": 38, SIFT_ID: 899, IMU_ID: 899}:
        raise SystemExit("walk counts drifted")
    (PUBLIC / "data" / "trajectory-20261119.json").write_text(json.dumps(payload, indent=2) + "\n")
    return {
        "coordinateFrame": WALK_FRAME,
        "counts": payload["counts"],
        "scoredSharedSamples": 36,
        "anchorFrame": 2,
        "sha256": series_payload["sha256"],
    }


def colorize(depth_mm: np.ndarray) -> np.ndarray:
    near_mm, far_mm = 200.0, 2500.0
    valid = depth_mm > 0
    index = np.zeros(depth_mm.shape, dtype=np.uint8)
    span = np.clip((far_mm - depth_mm[valid]) / (far_mm - near_mm), 0, 1)
    index[valid] = np.rint(span * 255).astype(np.uint8)
    color = cv2.applyColorMap(index, cv2.COLORMAP_TURBO)
    color[~valid] = 0
    return color


def export_depth_pair() -> dict[str, object]:
    recording = "20261106_084741"
    frame = 126
    raw_path = REPO / f"out/extract/{recording}/depth/{frame:06d}.png"
    rgb_path = REPO / f"out/extract/{recording}/rgb/{frame:06d}.png"
    raw = cv2.imread(str(raw_path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16:
        raise SystemExit(f"expected mono16 depth at {rel(raw_path)}")
    aligned = align_depth_to_color(raw.astype(np.float64))
    out_dir = PUBLIC / "media" / "depth"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_out = out_dir / f"{recording}_f{frame:06d}_depth.jpg"
    aligned_out = out_dir / f"{recording}_f{frame:06d}_depth_on_rgb.jpg"
    cv2.imwrite(str(raw_out), colorize(raw.astype(np.float64)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(str(aligned_out), colorize(aligned), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {
        "recording": recording,
        "frame": frame,
        "depthUnitsM": 0.001,
        "displayScaleM": [0.2, 2.5],
        "rawValidPixels": int(np.count_nonzero(raw)),
        "alignedValidPixels": int(np.count_nonzero(aligned)),
        "pixels": int(raw.size),
        "sources": [rel(rgb_path), rel(raw_path), "src/channels/rgbd/pose/depth_alignment.py"],
        "files": {
            "rgb": "media/wind-tripod-still.jpg",
            "rawDepth": rel(raw_out).removeprefix("page/public/"),
            "depthOnRgb": rel(aligned_out).removeprefix("page/public/"),
        },
    }


def copy_media() -> list[dict[str, str]]:
    copies = [
        ("report/fig/camera_motion.png", "media/camera-motion.png"),
        ("report/fig/motion_simulated_pairs.png", "media/motion-simulated-pairs.png"),
        ("report/fig/motion_simulated_no_orb.png", "media/motion-simulated-no-orb.png"),
        ("report/fig/precision_by_axis.png", "media/report-precision-by-axis.png"),
        ("report/fig/vo_success_by_axis.png", "media/report-pose-success-by-axis.png"),
        ("report/fig/vo_rotation_error_by_axis.png", "media/report-rotation-by-axis.png"),
        ("out/presentation/migrated_packages/grassvio_demo_talk/01_coordinate_offsets.png", "media/coordinate-offsets.png"),
        ("out/presentation/world_frame/20261106_085224/trajectory_wind.png", "media/trajectory-wind-085224.png"),
        ("out/analysis/sfm/20261119_073137/world/20261119_073137_xy_overlay.png", "media/trajectory-xy-20261119.png"),
        ("out/analysis/sfm/20261119_073137/world/20261119_073137_xyz_components.png", "media/trajectory-xyz-20261119.png"),
        ("out/analysis/sfm/20261119_073137/world/depth_map/registered_map.png", "media/registered-map-20261119.png"),
        ("out/analysis/sfm/20261119_073137/world/structure_world.ply", "media/structure-world-20261119.ply"),
        ("out/presentation/world_frame/joint/simulation_demo.mp4", "media/simulation-demo.mp4"),
        ("out/presentation/world_frame/joint/simulation_trajectory.png", "media/simulation-trajectory.png"),
        ("out/extract/20261106_084741/preview.mp4", "media/preview-20261106_084741.mp4"),
        ("out/extract/20261106_085224/preview.mp4", "media/preview-20261106_085224.mp4"),
        ("out/extract/20261106_085301/preview.mp4", "media/preview-20261106_085301.mp4"),
        ("references/docs/GrassVIO_pipeline.pdf", "media/GrassVIO_pipeline.pdf"),
        ("references/docs/GrassVIO_IMU.pdf", "docs/GrassVIO_IMU.pdf"),
        ("references/docs/overview.pdf", "docs/overview.pdf"),
        ("references/docs/frames_DoFs.pdf", "docs/frames_DoFs.pdf"),
        ("references/docs/frame_transform.pdf", "docs/frame_transform.pdf"),
        ("references/docs/transform.pdf", "docs/transform.pdf"),
        ("report/reliability_model.pdf", "docs/reliability_model.pdf"),
        ("report/midterm.pdf", "docs/midterm.pdf"),
    ]
    written = []
    for source, target in copies:
        src = REPO / source
        dst = PUBLIC / target
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not src.is_file():
            raise SystemExit(f"missing source {source}")
        shutil.copy2(src, dst)
        written.append({"source": source, "publicPath": target, "sha256": sha256(src)})
    return written


def video_probe(path: Path) -> dict[str, str]:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    return {key: str(stream.get(key, "")) for key in ("codec_name", "width", "height", "avg_frame_rate", "nb_frames", "duration")}


def _blank(text: str | None) -> float | None:
    if text is None or text.strip() == "":
        return None
    return round(float(text), 6)


def export_frame_pairs() -> dict[str, object]:
    path = REPO / "out/analysis/visual_inertial/dual_imu/20261119_073137/pairs_dual.csv"
    grouped: dict[str, list[dict[str, str]]] = {name: [] for name in METHODS}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            grouped[row["method"]].append(row)
    if any(len(rows) != 900 for rows in grouped.values()):
        raise SystemExit("pairs_dual.csv is not 900 pairs for every method")
    reference = grouped["orb"]
    for index, row in enumerate(reference):
        for name in METHODS:
            other = grouped[name][index]
            if (other["source_frame"], other["target_frame"], other["t0_ns"], other["t1_ns"]) != (
                row["source_frame"],
                row["target_frame"],
                row["t0_ns"],
                row["t1_ns"],
            ):
                raise SystemExit(f"pair {index} is not aligned across methods")
            for column in (
                "imu_zero_rotation_deg",
                "imu_zero_translation_mm",
                "imu_fit_rotation_deg",
                "imu_fit_translation_mm",
            ):
                if other[column] != row[column]:
                    raise SystemExit(f"IMU column {column} differs at pair {index}")
    hog_miss = [int(row["source_frame"]) for row in grouped["hog"] if row["visual_status"] != "ok"]
    if hog_miss != [574]:
        raise SystemExit(f"HOG misses are {hog_miss}, expected source frame 574")
    expected_peaks = {
        "orb": 545.964685,
        "sift": 32.617975,
        "hog": 298.876798,
        "bfm": 202.836593,
    }
    methods = []
    for name in METHODS:
        translations = [_blank(row["visual_translation_mm"]) for row in grouped[name]]
        peak = max(value for value in translations if value is not None)
        if abs(peak - expected_peaks[name]) > 5e-7:
            raise SystemExit(f"{name} translation peak is {peak}")
        methods.append(
            {
                "id": name,
                "rotationDeg": [_blank(row["visual_rotation_deg"]) for row in grouped[name]],
                "translationMm": translations,
                "valid": sum(row["visual_status"] == "ok" for row in grouped[name]),
            }
        )
    def imu(prefix: str) -> dict[str, object]:
        rotation = [_blank(row[f"{prefix}_rotation_deg"]) for row in reference]
        return {
            "rotationDeg": rotation,
            "translationMm": [_blank(row[f"{prefix}_translation_mm"]) for row in reference],
            "validRotation": sum(value is not None for value in rotation),
        }

    zero = imu("imu_zero")
    fitted = imu("imu_fit")
    if zero["validRotation"] != 898 or fitted["validRotation"] != 898:
        raise SystemExit("IMU rotation is not valid on 898 pairs")
    document = {
        "recording": "20261119_073137",
        "pairCount": 900,
        "sourceFrames": [int(row["source_frame"]) for row in reference],
        "targetFrames": [int(row["target_frame"]) for row in reference],
        "t0Ns": [row["t0_ns"] for row in reference],
        "t1Ns": [row["t1_ns"] for row in reference],
        "methods": methods,
        "imuZero": zero,
        "imuFitted": fitted,
    }
    destination = PUBLIC / "data" / "frame-pairs-20261119.json"
    destination.write_text(json.dumps(document) + "\n")
    return {"file": "data/frame-pairs-20261119.json", "sha256": sha256(destination), "pairCount": 900}


def export_combined_motion() -> dict[str, object]:
    source = REPO / "out/analysis/rgbd/combined_rerun/20260926_155419/pairs.json"
    document = json.loads(source.read_text())
    if document["pairCount"] != 30 or document["sourceFrames"] != [
        0, 2, 4, 6, 7, 9, 11, 13, 15, 17, 19, 20, 22, 24, 26, 28, 30, 32, 34, 35, 37, 39, 41, 43, 45, 47, 48, 50, 52, 54,
    ]:
        raise SystemExit("combined rerun is not the 30 picked source frames")
    posed = {method["id"]: method["posed"] for method in document["methods"]}
    if posed != {"orb": 30, "sift": 30, "hog": 0, "bfm": 30}:
        raise SystemExit(f"combined pose counts are {posed}")
    public = {
        "recording": document["recording"],
        "pairCount": 30,
        "rerun": True,
        "sourceFrames": document["sourceFrames"],
        "motionXyzM": document["motionXyzM"],
        "motionRpyDeg": document["motionRpyDeg"],
        "truth": document["truth"],
        "coordinateFrame": document["coordinateFrame"],
        "methods": document["methods"],
        "provenance": {
            "cell": "out/simulation/combined_rerun/20260926_155419/combined",
            "solver": document["provenance"]["solver"],
            "depth": document["provenance"]["depth"],
            "note": "Regenerated from the 155419 extract. The report PNGs are the original figures.",
        },
    }
    destination = PUBLIC / "data" / "combined-motion-20260926.json"
    destination.write_text(json.dumps(public) + "\n")
    return {"file": "data/combined-motion-20260926.json", "sha256": sha256(destination), "pairCount": 30, "posed": posed}


def _rounded_sample(frame: str, timestamp: str, x: str, y: str, z: str) -> dict[str, object]:
    return {
        "frame": int(frame),
        "timestampNs": timestamp,
        "x": round(float(x), 6),
        "y": round(float(y), 6),
        "z": round(float(z), 6),
    }


def export_sfm_recordings() -> dict[str, object]:
    world = json.loads((REPO / "out/analysis/sfm/20261119_073137/world/world_frame.json").read_text())
    basis = json.loads((REPO / "out/analysis/visual_inertial/dual_imu/20261119_073137/world_frame.json").read_text())
    if world["format"] != "grassvio-world-frame-v1" or world["reference"]["frame"] != 2:
        raise SystemExit("073137 world frame is not the verified frame-2 export")
    if world["scale"]["applied_again"] or abs(world["scale"]["coefficient_m_per_unit"] - 0.28425320957439104) > 1e-12:
        raise SystemExit("073137 scale was not applied once at 0.28425320957439104")
    with (REPO / "out/analysis/sfm/20261119_073137/world/sfm_world.csv").open(newline="") as handle:
        walk_rows = [
            _rounded_sample(row["frame"], row["timestamp_ns"], row["world_x_m"], row["world_y_m"], row["world_z_m"])
            for row in csv.DictReader(handle)
        ]
    if len(walk_rows) != 38 or walk_rows[0]["frame"] != 0 or walk_rows[-1]["frame"] != 900:
        raise SystemExit("073137 registered span is not 38 views from frame 0 to 900")
    anchor = next(row for row in walk_rows if row["frame"] == 2)
    if anchor["timestampNs"] != "1795091497419595703":
        raise SystemExit("073137 anchor timestamp does not match the world sidecar")
    stored = basis["gravity_provenance"]["stored_metadata"]
    walk = {
        "id": "20261119_073137",
        "color": "#1665a3",
        "coordinateFrame": "grassvio-world-frame-v1",
        "origin": "Origin is the ground under the frame-2 camera. z is up.",
        "yaw": "x is that camera’s horizontal heading. y is left.",
        "groundDefined": True,
        "anchorFrame": 2,
        "anchorTimestampNs": "1795091497419595703",
        "registered": 38,
        "firstFrame": 0,
        "lastFrame": 900,
        "scaleMPerUnit": world["scale"]["coefficient_m_per_unit"],
        "gravity": (
            f"Gravity is IMU rest, same body axes, anchor inside the rest. "
            f"Accel magnitude {stored['accel_magnitude_m_s2']:.4f} m/s^2."
        ),
        "samples": walk_rows,
    }
    others = []
    for recording, color in (("20261119_074041", "#b45c32"), ("20261119_074200", "#2f6b4f")):
        folder = REPO / "out/analysis/sfm" / recording / "gravity_world"
        meta_path = folder / "gravity_frame.json"
        if not meta_path.is_file():
            raise SystemExit(f"{recording} has no gravity_world export")
        meta = json.loads(meta_path.read_text())
        if meta["format"] != "recording-gravity-frame-v1" or meta["ground_z0"] or meta["shared_origin_with_other_recordings"]:
            raise SystemExit(f"{recording} is not an independent gravity frame")
        if not meta["scale"]["usable"] or meta["scale"]["applied_again"]:
            raise SystemExit(f"{recording} metric scale is not usable once")
        with (folder / "sfm_gravity.csv").open(newline="") as handle:
            samples = [
                _rounded_sample(row["frame"], row["timestamp_ns"], row["x_m"], row["y_m"], row["z_m"])
                for row in csv.DictReader(handle)
            ]
        if len(samples) != meta["registered"]:
            raise SystemExit(f"{recording} sample count does not match the gravity document")
        origin = next(row for row in samples if row["frame"] == meta["anchor_frame"])
        if abs(origin["x"]) > 1e-4 or abs(origin["y"]) > 1e-4 or abs(origin["z"]) > 1e-4:
            raise SystemExit(f"{recording} anchor is not at the origin")
        if str(origin["timestampNs"]) != str(meta["anchor_timestamp_ns"]):
            raise SystemExit(f"{recording} anchor timestamp disagrees with the CSV")
        gravity = meta["gravity"]
        others.append(
            {
                "id": recording,
                "color": color,
                "coordinateFrame": meta["format"],
                "origin": "Origin is the anchor camera. Ground height was not measured.",
                "yaw": "Heading is this camera’s own horizontal heading.",
                "groundDefined": False,
                "anchorFrame": meta["anchor_frame"],
                "anchorTimestampNs": str(meta["anchor_timestamp_ns"]),
                "registered": meta["registered"],
                "firstFrame": meta["first_frame"],
                "lastFrame": meta["last_frame"],
                "scaleMPerUnit": meta["scale"]["coefficient_m_per_unit"],
                "gravity": (
                    f"Gravity source {gravity['source']}, same body axes {gravity['same_body_axes']}. "
                    f"Anchor minus rest start {gravity['anchor_minus_rest_start_s']:.4f} s. "
                    f"Half-period direction change {gravity['half_period_direction_deg']:.4f}°. "
                    f"Accel magnitude {gravity['accel_magnitude_m_s2']:.4f} m/s^2."
                ),
                "samples": samples,
            }
        )
    document = {
        "sharedOrigin": False,
        "note": (
            "073137 uses the verified ground-origin world. 074041 and 074200 each use their own "
            "gravity frame. Anchor-relative view subtracts each anchor and does not share a lawn."
        ),
        "recordings": [walk, *others],
    }
    destination = PUBLIC / "data" / "sfm-recordings.json"
    destination.write_text(json.dumps(document) + "\n")
    return {
        "file": "data/sfm-recordings.json",
        "sha256": sha256(destination),
        "recordings": [
            {"id": item["id"], "registered": item["registered"], "anchorFrame": item["anchorFrame"]}
            for item in document["recordings"]
        ],
    }


def main() -> None:
    descriptors = export_descriptors()
    replay = export_wind()
    walk = export_trajectory()
    pairs = export_frame_pairs()
    combined = export_combined_motion()
    recordings = export_sfm_recordings()
    depth = export_depth_pair()
    media = copy_media()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()
    videos = {
        "media/simulation-demo.mp4": video_probe(PUBLIC / "media/simulation-demo.mp4"),
        "media/preview-20261106_084741.mp4": video_probe(PUBLIC / "media/preview-20261106_084741.mp4"),
        "media/preview-20261106_085224.mp4": video_probe(PUBLIC / "media/preview-20261106_085224.mp4"),
        "media/preview-20261106_085301.mp4": video_probe(PUBLIC / "media/preview-20261106_085301.mp4"),
    }
    demo = videos["media/simulation-demo.mp4"]
    if demo["codec_name"] != "h264" or demo["nb_frames"] != "121" or demo["avg_frame_rate"] != "10/1":
        raise SystemExit("simulation demo is not the 121-frame 10 fps H.264 clip")
    manifest = {
        "repoHead": head,
        "researchBaseline": "af8aaea",
        "note": "Public files are the website inputs. Regenerating this manifest requires the local out/ and references/ trees; the production build does not.",
        "descriptorChecks": {
            "bfmOrder": 5,
            "bfmYaw20Precision": descriptors["axes"]["yaw"]["levels"][-1]["precision"]["bfm"],  # type: ignore[index]
            "bfmZ02Precision": descriptors["axes"]["z"]["levels"][-1]["precision"]["bfm"],  # type: ignore[index]
            "hogYaw20PoseSuccess": "1/450",
            "siftPoseSuccess": "450/450 on every one-axis cell",
        },
        "depthFrame": depth,
        "videos": videos,
        "files": media,
        "windReplay": {
            "file": "data/wind-replay.json",
            "coordinateFrame": replay["coordinateFrame"],
            "poseTableSha256": replay["poseTableSha256"],
            "videoSyncedToReplay": False,
        },
        "walk": {
            "file": "data/trajectory-series-20261119.json",
            "coordinateFrame": walk["coordinateFrame"],
            "counts": walk["counts"],
            "scoredSharedSamples": walk["scoredSharedSamples"],
            "anchorFrame": walk["anchorFrame"],
            "sha256": walk["sha256"],
        },
        "framePairs": pairs,
        "combinedMotion": combined,
        "sfmRecordings": recordings,
        "gaps": [
            "Per-frame retained/rejected match arrows are not in this export. The simulation clip is the published 0 degree trajectory animation, not a lawn overlay.",
            "A Three.js point-cloud viewer is not included. The registered depth map and the PLY download are the SfM structure view.",
        ],
    }
    (PUBLIC / "data" / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"exported {len(media)} files; descriptor, wind, and walk checks passed")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--only":
        for name in sys.argv[2:]:
            result = globals()[name]()
            print(name, result)
    else:
        main()
