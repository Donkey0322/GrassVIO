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


def export_wind() -> None:
    cases_path = REPO / "out/analysis/rgbd/reliability/joint_search/joint-8b97b9a71985/full/cases.csv"
    frames_path = cases_path.with_name("frames.csv")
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
    reached: dict[tuple[str, str], int] = {}
    with frames_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                row["recording"] == PRIMARY["recording"]
                and row["condition"] == PRIMARY["condition"]
                and row["view_count"] == "121"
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
    payload = {
        **PRIMARY,
        "coordinateFrame": "grassvio-simulation-world-frame-v1",
        "sources": [rel(cases_path), rel(frames_path)],
        "cards": cards,
    }
    (PUBLIC / "data" / "wind-primary.json").write_text(json.dumps(payload, indent=2) + "\n")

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
    }
    (PUBLIC / "data" / "wind-handheld.json").write_text(json.dumps(handheld, indent=2) + "\n")


def export_trajectory() -> None:
    summary_path = REPO / "out/analysis/sfm/20261119_073137/world/comparison_summary.json"
    summary = json.loads(summary_path.read_text())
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
        "imuSeries": "imu_fitted_to_sift_rgbd",
        "imuLabel": "RGB-D-assisted IMU",
        "sources": [
            rel(summary_path),
            "out/analysis/sfm/20261119_073137/world/summary.md",
            rel(orb_path),
        ],
        "orbslam3": orb_rows,
    }
    if payload["counts"].get("sfm") != 38:
        raise SystemExit("SfM view count is not 38")
    (PUBLIC / "data" / "trajectory-20261119.json").write_text(json.dumps(payload, indent=2) + "\n")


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


def main() -> None:
    descriptors = export_descriptors()
    export_wind()
    export_trajectory()
    depth = export_depth_pair()
    media = copy_media()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()
    videos = {
        "media/simulation-demo.mp4": video_probe(PUBLIC / "media/simulation-demo.mp4"),
        "media/preview-20261106_084741.mp4": video_probe(PUBLIC / "media/preview-20261106_084741.mp4"),
        "media/preview-20261106_085224.mp4": video_probe(PUBLIC / "media/preview-20261106_085224.mp4"),
        "media/preview-20261106_085301.mp4": video_probe(PUBLIC / "media/preview-20261106_085301.mp4"),
    }
    if videos["media/simulation-demo.mp4"]["codec_name"] != "h264":
        raise SystemExit("simulation demo is not H.264")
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
        "gaps": [
            "Interactive wind replay and per-frame retained/rejected arrows are not in this export.",
            "Interactive equal-aspect trajectory series are not in this export; static XY/XYZ figures are.",
            "A Three.js point-cloud viewer is not included. The PLY is a download.",
        ],
    }
    (PUBLIC / "data" / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"exported {len(media)} files; descriptor and wind checks passed")


if __name__ == "__main__":
    main()
