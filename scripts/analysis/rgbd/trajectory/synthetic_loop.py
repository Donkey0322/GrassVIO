"""Render three known planar routes and score them with the official VO tools.

Ground truth is written beside the recording and is read only after
``scripts.analysis.rgbd.trajectory.odometry`` and
``scripts.analysis.rgbd.trajectory.revisit_pose`` have finished.

    .venv/bin/python scripts/synthetic_loop.py \
        --texture out/extract/20260926_102608b/rgb/000020.png \
        --out out/analysis/rgbd/trajectory/loop/synthetic
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from extract.repo import repo_root

ROOT = repo_root()

from channels.rgbd.method.errors import FeatureError  # noqa: E402
from channels.rgbd.simulation.loop_route import (  # noqa: E402
    exact_return_route,
    load_texture,
    near_return_route,
    open_route,
    write_sequence,
)
from extract.frames import list_frames  # noqa: E402
from extract.recording import ensure_extract  # noqa: E402
from scripts.analysis.rgbd.trajectory.acceptance import (  # noqa: E402
    DEFAULT_MAX_POSITION_ERROR_M,
    DEFAULT_MAX_ROTATION_ERROR_DEG,
    assess_route,
    exit_code,
)
from scripts.analysis.support.inputs import source_rows  # noqa: E402
from scripts.analysis.trajectory_world import REFERENCE_POSES  # noqa: E402

ROUTES = (exact_return_route, near_return_route, open_route)
_ROW_KEYS = (
    "route",
    "true_distance_m",
    "true_rotation_deg",
    "vo_exit",
    "vo_attempts",
    "vo_successes",
    "vo_last_frame",
    "vo_reached_end",
    "vo_distance_m",
    "vo_rotation_deg",
    "vo_position_error_m",
    "vo_rotation_error_deg",
    "vo_stall",
    "pair_exit",
    "pair_status",
    "pair_reason",
    "pair_matches",
    "pair_with_depth",
    "pair_inliers",
    "pair_reprojection_px",
    "pair_distance_m",
    "pair_rotation_deg",
    "pair_position_error_m",
    "pair_rotation_error_deg",
    "passed",
)


def _default_texture(source_root: Path, data_root: Path) -> Path:
    recording, frame = source_rows("synthetic_loop")[0]
    dataset = ensure_extract(recording, source_root, data_root)
    match = next((item for item in list_frames(dataset) if item.index == frame), None)
    if match is None:
        raise FeatureError(f"frame {frame} is not in {dataset / 'rgb_timestamps.csv'}")
    return dataset / "rgb" / match.filename


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    raw = ["--source-root" if item == "--input" else item for item in raw]
    parser = argparse.ArgumentParser(
        description="Check RGB-D VO and frame-pair verification on known planar routes"
    )
    parser.add_argument(
        "--texture",
        type=Path,
        default=None,
        help="Override the texture in data/experiments/sources.csv",
    )
    parser.add_argument("--source-root", type=Path, default=ROOT / "out" / "extract")
    parser.add_argument("--input", type=Path, default=None, help="Same as --source-root.")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    public_out = ROOT / "out" / "analysis" / "rgbd" / "trajectory" / "loop" / "synthetic"
    parser.add_argument("--out", type=Path, default=public_out)
    parser.add_argument("--max-position-error-m", type=float, default=DEFAULT_MAX_POSITION_ERROR_M)
    parser.add_argument(
        "--max-rotation-error-deg", type=float, default=DEFAULT_MAX_ROTATION_ERROR_DEG
    )
    args = parser.parse_args(raw)
    try:
        texture_path = args.texture or _default_texture(args.source_root, args.data)
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not texture_path.is_file():
        print(f"texture not found: {texture_path}", file=sys.stderr)
        return 1
    texture = load_texture(texture_path)
    args.texture = texture_path
    source = str(args.texture)
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    failures: list[str] = []
    for builder in ROUTES:
        route = builder()
        folder = args.out / route.name
        dataset = folder / "dataset"
        truth = folder / "truth"
        coverage = write_sequence(texture, route, dataset, truth, texture_source=source)
        print(
            f"{route.name}: {route.steps} steps, "
            f"coverage min {coverage['min_coverage']:.3f} end {coverage['end_coverage']:.3f}",
            flush=True,
        )
        vo = folder / "vo"
        pair = folder / "pair"
        last = route.views[-1].index
        vo_code = _run(
            [
                sys.executable,
                "-m",
                "scripts.analysis.rgbd.trajectory.odometry",
                "--dataset",
                str(dataset),
                "--out",
                str(vo),
                "--method",
                "sift",
                "--reliability",
                "off",
            ]
        )
        pair_code = _run(
            [
                sys.executable,
                "-m",
                "scripts.analysis.rgbd.trajectory.revisit_pose",
                "--dataset",
                str(dataset),
                "--a",
                "0",
                "--b",
                str(last),
                "--out",
                str(pair),
            ]
        )
        row, route_failures = _compare(
            route.name,
            truth,
            vo,
            pair,
            vo_code,
            pair_code,
            args.max_position_error_m,
            args.max_rotation_error_deg,
        )
        rows.append(row)
        failures.extend(route_failures)
    report = _text(rows, args.max_position_error_m, args.max_rotation_error_deg, failures)
    _write_table(args.out / "comparison.csv", rows)
    (args.out / "comparison.txt").write_text(report, encoding="utf-8")
    (args.out / "failures.txt").write_text(_failure_text(failures), encoding="utf-8")
    _plot(args.out / "routes.png", args.out, rows)
    (args.out / "commands.txt").write_text(
        _commands(
            args.texture,
            args.out,
            args.max_position_error_m,
            args.max_rotation_error_deg,
        ),
        encoding="utf-8",
    )
    print(report)
    return exit_code(failures)


def _run(command: list[str]) -> int:
    completed = subprocess.run(command, cwd=ROOT, check=False)
    return int(completed.returncode)


def _compare(
    name: str,
    truth: Path,
    vo: Path,
    pair: Path,
    vo_code: int,
    pair_code: int,
    max_position_error_m: float,
    max_rotation_error_deg: float,
) -> tuple[dict[str, str], list[str]]:
    endpoint_path = truth / "endpoint.json"
    try:
        endpoint = json.loads(endpoint_path.read_text(encoding="utf-8"))
        true_rotation = np.asarray(endpoint["rotation"], dtype=np.float64)
        true_center = np.asarray(endpoint["camera_center_m"], dtype=np.float64)
        frame_count = int(endpoint["frames"])
        true_distance = float(endpoint["distance_m"])
        true_angle = float(endpoint["rotation_deg"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        blank = {key: "" for key in _ROW_KEYS}
        blank["route"] = name
        blank["passed"] = "no"
        return blank, [f"{name}: truth endpoint.json is malformed: {exc}"]
    trajectory, trajectory_problem = _load_table(vo / REFERENCE_POSES)
    attempts, attempts_problem = _load_table(vo / "attempts.csv")
    direct_rows, direct_problem = _load_table(pair / "result.csv")
    direct = None if direct_rows is None else (direct_rows[0] if direct_rows else {})
    return assess_route(
        name,
        frame_count=frame_count,
        true_rotation=true_rotation,
        true_center=true_center,
        true_distance_m=true_distance,
        true_rotation_deg=true_angle,
        trajectory=trajectory,
        attempts=attempts,
        direct=direct,
        vo_code=vo_code,
        pair_code=pair_code,
        trajectory_problem=trajectory_problem,
        attempts_problem=attempts_problem,
        direct_problem=direct_problem,
        max_position_error_m=max_position_error_m,
        max_rotation_error_deg=max_rotation_error_deg,
    )


def _load_table(path: Path) -> tuple[list[dict[str, str]] | None, str | None]:
    if not path.is_file():
        return None, f"missing {path}"
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle)), None
    except csv.Error as exc:
        return None, f"{path} is malformed: {exc}"


def _write_table(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_ROW_KEYS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)  # pyright: ignore[reportArgumentType]


def _text(
    rows: list[dict[str, str]],
    max_position_error_m: float,
    max_rotation_error_deg: float,
    failures: list[str],
) -> str:
    lines = [
        "Static-plane check. Ground truth is used only after the estimate is saved.",
        (
            f"Engineering limits: position error {max_position_error_m} m, "
            f"rotation error {max_rotation_error_deg} deg. "
            "These limits apply to the controlled planar sequences."
        ),
        "Errors are computed from the saved rotation matrix and position at full precision.",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"{row['route']}: true distance {row['true_distance_m']} m, "
                f"true rotation {row['true_rotation_deg']} deg",
                f"  stepwise VO: successes {row['vo_successes']}/{row['vo_attempts']}, "
                f"last frame {row['vo_last_frame']}, reached end {row['vo_reached_end']}, "
                f"distance from start {row['vo_distance_m']} m, "
                f"rotation {row['vo_rotation_deg']} deg, "
                f"position error {row['vo_position_error_m']} m, "
                f"rotation error {row['vo_rotation_error_deg']} deg",
                f"  stall: {row['vo_stall'] or 'no failure'}",
                f"  direct registration: {row['pair_status']} {row['pair_reason']}, "
                f"matches {row['pair_matches']}, valid depth {row['pair_with_depth']}, "
                f"inliers {row['pair_inliers']}, reprojection {row['pair_reprojection_px']} px, "
                f"distance {row['pair_distance_m']} m, rotation {row['pair_rotation_deg']} deg, "
                f"position error {row['pair_position_error_m']} m, "
                f"rotation error {row['pair_rotation_error_deg']} deg, "
                f"passed {row.get('passed', '')}",
                "",
            ]
        )
    lines.append(_failure_text(failures))
    return "\n".join(lines)


def _failure_text(failures: list[str]) -> str:
    if not failures:
        return "Failures:\nnone\n"
    lines = ["Failures:", *(f"- {item}" for item in failures), ""]
    return "\n".join(lines)


def _plot(path: Path, root: Path, rows: list[dict[str, str]]) -> None:
    canvas = np.full((720, 1080, 3), 255, dtype=np.uint8)
    panels = (360, 360, 360)
    for panel, row in enumerate(rows):
        left = panel * panels[panel]
        truth, _truth_problem = _load_table(root / row["route"] / "truth" / "poses.csv")
        estimated, _vo_problem = _load_table(root / row["route"] / "vo" / "trajectory.csv")
        truth = truth or []
        estimated = estimated or []
        tile = canvas[:, left : left + 340].copy()
        _draw(tile, truth, estimated, row["route"])
        canvas[:, left : left + 340] = tile
    cv2.imwrite(str(path), canvas)


def _draw(
    panel: np.ndarray,
    truth: list[dict[str, str]],
    estimated: list[dict[str, str]],
    title: str,
) -> None:
    cv2.putText(panel, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    true_xy = [(float(row["cx_m"]), float(row["cy_m"])) for row in truth]
    est_xy = [(float(row["world_x_m"]), float(row["world_y_m"])) for row in estimated]
    cv2.putText(
        panel,
        "Simulation world XY (m)",
        (12, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    points = true_xy + est_xy
    if not points:
        return
    xs = [item[0] for item in points]
    ys = [item[1] for item in points]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 0.05)
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))

    def locate(x: float, y: float) -> tuple[int, int]:
        px = int(170 + (x - cx) / span * 260)
        py = int(380 - (y - cy) / span * 260)
        return px, py

    _polyline(panel, [locate(*item) for item in true_xy], (180, 80, 0))
    _polyline(panel, [locate(*item) for item in est_xy], (0, 100, 220))
    cv2.putText(
        panel, "truth", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 80, 0), 1, cv2.LINE_AA
    )
    cv2.putText(panel, "vo", (90, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 220), 1, cv2.LINE_AA)


def _polyline(
    image: np.ndarray, points: list[tuple[int, int]], color: tuple[int, int, int]
) -> None:
    if len(points) < 2:
        return
    cv2.polylines(image, [np.asarray(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)


def _commands(
    texture: Path,
    output: Path,
    max_position_error_m: float,
    max_rotation_error_deg: float,
) -> str:
    lines = [
        "Generate and check:",
        "",
        ".venv/bin/python scripts/synthetic_loop.py \\",
        f"  --texture {texture} \\",
        f"  --out {output} \\",
        f"  --max-position-error-m {max_position_error_m} \\",
        f"  --max-rotation-error-deg {max_rotation_error_deg}",
        "",
        "The estimator reads only dataset/. Ground truth is in truth/ and is used after "
        "the estimate.",
        "The engineering limits are position and rotation error caps for the controlled "
        "planar sequences.",
        "",
    ]
    for name, last in (("exact", "60"), ("near", "60"), ("open", "60")):
        lines.extend(
            [
                ".venv/bin/python -m scripts.analysis.rgbd.trajectory.odometry \\",
                f"  --dataset {output / name / 'dataset'} \\",
                f"  --out {output / name / 'vo'} \\",
                "  --method sift --reliability off",
                "",
                ".venv/bin/python -m scripts.analysis.rgbd.trajectory.revisit_pose \\",
                f"  --dataset {output / name / 'dataset'} \\",
                f"  --a 0 --b {last} \\",
                f"  --out {output / name / 'pair'}",
                "",
            ]
        )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
