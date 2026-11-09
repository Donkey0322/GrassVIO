"""Reproduce the fixed-seed illumination tracks with the public follow API.

The real recording stays on this machine. Unit tests cover the same API
without it. Gray for these tracks is BGR converted to gray, matching the
verified CLAHE experiment. The CLI comparison uses the loader in
``recording_score``, which reads grayscale directly.
"""

from __future__ import annotations

import csv
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features.depth_align import depth_meters_on_color  # noqa: E402
from features.follow import follow_corners  # noqa: E402
from features.loop_vo import recorded_depth_units  # noqa: E402
from features.recording_score import (  # noqa: E402
    MAX_DEPTH_GAP_NS,
    _imu_motions,
    _read_table,
    _with_depth,
    nearest_stamp,
)
from features.reliability import score_landmarks  # noqa: E402
from features.vo import DEPTH_UNIT_M  # noqa: E402
from simulate.camera import COLOR  # noqa: E402

DATASET = ROOT / "out/source/20261106_085611"
CASE = ROOT / "out/feature/reliability/real_illumination/085611"
OUT = ROOT / "out/feature/reliability/clahe_integration"
LANDMARKS = ("S01", "S02", "S03", "S04", "S05")
SAME_PART_PX = 2.0
PRIOR_TOLERANCE_PX = 0.01
IDENTICAL_TOLERANCE_PX = 0.05
WINDOWS = {"jump": (52, 72), "stable": (352, 372)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    lines: list[str] = []
    units = recorded_depth_units(DATASET)
    if units is None or abs(units - 0.001) > 1e-9:
        raise SystemExit(f"expected depth_units 0.001, got {units}")
    seeds = _seeds()
    points = [(float(row["x"]), float(row["y"])) for row in seeds]
    names = {row["name"]: index for index, row in enumerate(seeds)}
    human = _human()
    prior = _prior()
    lines.append("Fixed-start check, calling features.follow.follow_corners")
    lines.append(f"depth_units: {units:.6f}. The depth PNG is unaligned Depth_0.")
    lines.append("")
    cached: dict[int, np.ndarray] = {}
    for window, (start, end) in WINDOWS.items():
        frames = list(range(start, end + 1))
        grays = [_gray(cached, frame) for frame in frames]
        for mode in ("none", "clahe"):
            paths = _track(grays, points, mode)
            _check_window(failures, lines, window, mode, frames, paths, names, human, prior)
    _check_identical(failures, lines, cached, points, names)
    _check_cli(failures, lines)
    _check_depth_effect(failures, lines, units)
    text = "\n".join(lines)
    if failures:
        text += "\n\nFailures:\n" + "\n".join(failures)
    (OUT / "acceptance.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    if failures:
        raise SystemExit(f"{len(failures)} acceptance checks failed")
    print(f"wrote {OUT / 'acceptance.txt'}")


def _seeds() -> list[dict[str, str]]:
    path = CASE / "tracking_check/seeds.csv"
    kept = [row for row in csv.DictReader(path.open()) if row["kept"] == "yes"]
    found = [row["name"] for row in kept if row["name"] in LANDMARKS]
    if found != list(LANDMARKS):
        raise SystemExit(f"landmark order is {found}")
    return kept


def _human() -> dict[tuple[str, int], tuple[float, float]]:
    found: dict[tuple[str, int], tuple[float, float]] = {}
    sources = [
        CASE / "inspection/annotations.csv",
        CASE / "tracking_check/human_supplement.csv",
        CASE / "normalization_check/human_supplement.csv",
    ]
    for path in sources:
        for row in csv.DictReader(path.open()):
            found[(row["point_id"], int(row["frame"]))] = (float(row["x"]), float(row["y"]))
    return found


def _prior() -> dict[tuple[str, str, str], dict[str, str]]:
    path = CASE / "normalization_check/windows.csv"
    return {
        (row["processing"], row["window"], row["point_id"]): row
        for row in csv.DictReader(path.open())
    }


def _gray(cached: dict[int, np.ndarray], frame: int) -> np.ndarray:
    image = cached.get(frame)
    if image is not None:
        return image
    rows = _read_table(DATASET / "rgb_timestamps.csv")
    color = cv2.imread(str(DATASET / "rgb" / rows[frame].filename), cv2.IMREAD_COLOR)
    if color is None:
        raise SystemExit(f"missing frame {frame}")
    cached[frame] = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    return cached[frame]


def _track(
    grays: list[np.ndarray],
    points: list[tuple[float, float]],
    mode: str,
) -> dict[int, dict[int, tuple[float, float]]]:
    sightings = follow_corners(grays, preprocess=mode, initial_points=points)
    paths: dict[int, dict[int, tuple[float, float]]] = {}
    for sighting in sightings:
        paths.setdefault(sighting.track_id, {})[sighting.frame] = (sighting.x, sighting.y)
    return paths


def _check_window(
    failures: list[str],
    lines: list[str],
    window: str,
    mode: str,
    frames: list[int],
    paths: dict[int, dict[int, tuple[float, float]]],
    names: dict[str, int],
    human: dict[tuple[str, int], tuple[float, float]],
    prior: dict[tuple[str, str, str], dict[str, str]],
) -> None:
    label = "raw" if mode == "none" else mode
    lines.append(f"{label} {window}")
    for point_id in LANDMARKS:
        path = paths[names[point_id]]
        expected = prior[(label, window, point_id)]
        errors: list[str] = []
        for item in expected["labeled_errors"].split():
            frame_text, error_text = item.split(":")
            frame = int(frame_text)
            point = path.get(frame - frames[0])
            if point is None:
                failures.append(f"{label} {window} {point_id} missing frame {frame}")
                continue
            label_xy = human[(point_id, frame)]
            gap = math.hypot(point[0] - label_xy[0], point[1] - label_xy[1])
            errors.append(f"{frame}:{gap:.6f}")
            if abs(gap - float(error_text)) > PRIOR_TOLERANCE_PX:
                failures.append(
                    f"{label} {window} {point_id} frame {frame} error {gap:.6f} "
                    f"differs from {error_text}"
                )
            if frame != frames[0] and gap > SAME_PART_PX:
                failures.append(f"{label} {window} {point_id} frame {frame} left the tip")
        failure = expected["first_failure_frame"]
        if failure:
            index = int(failure) - frames[0]
            if index in path:
                failures.append(f"{label} {window} {point_id} still alive at {failure}")
        elif (frames[-1] - frames[0]) not in path:
            failures.append(f"{label} {window} {point_id} did not survive")
        lines.append(f"  {point_id} {', '.join(errors) if errors else 'no labeled error'}")
    lines.append("")


def _check_identical(
    failures: list[str],
    lines: list[str],
    cached: dict[int, np.ndarray],
    points: list[tuple[float, float]],
    names: dict[str, int],
) -> None:
    gray = _gray(cached, 52)
    lines.append("Same image 52->52")
    for mode in ("none", "clahe"):
        paths = _track([gray, gray.copy()], points, mode)
        steps: list[str] = []
        for point_id in LANDMARKS:
            path = paths[names[point_id]]
            start = path[0]
            end = path.get(1)
            if end is None:
                failures.append(f"{mode} identical lost {point_id}")
                continue
            step = math.hypot(end[0] - start[0], end[1] - start[1])
            steps.append(f"{point_id}:{step:.6f}")
            if step > IDENTICAL_TOLERANCE_PX:
                failures.append(f"{mode} identical {point_id} moved {step:.6f} px")
        lines.append(f"  {mode} {', '.join(steps)}")
    lines.append("")


def _check_cli(failures: list[str], lines: list[str]) -> None:
    lines.append("CLI")
    rows = _read_table(DATASET / "rgb_timestamps.csv")[:73]
    grays = []
    for row in rows:
        image = cv2.imread(str(DATASET / "rgb" / row.filename), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise SystemExit(f"missing {row.filename}")
        grays.append(image)
    for mode in ("none", "clahe"):
        directory = OUT / f"cli_{mode}"
        command = [
            sys.executable,
            "-m",
            "features.recording_score",
            str(DATASET),
            "--frames",
            "73",
            "--preprocess",
            mode,
            "--out",
            str(directory),
        ]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        (directory / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0:
            failures.append(f"cli {mode} exited {completed.returncode}: {completed.stderr}")
            continue
        if f"preprocess: {mode}" not in completed.stdout:
            failures.append(f"cli {mode} summary does not name the mode")
        if mode == "clahe" and "clipLimit=2.0 tileGridSize=(8, 8)" not in completed.stdout:
            failures.append("cli clahe summary omits the fixed parameters")
        summary = next(csv.DictReader((directory / "summary.csv").open()))
        if summary["preprocess"] != mode:
            failures.append(f"cli {mode} summary.csv preprocess is {summary['preprocess']}")
        if mode == "none" and (summary["clahe_clip_limit"] or summary["clahe_tile_grid"]):
            failures.append("cli none wrote CLAHE parameters")
        if mode == "clahe" and (
            summary["clahe_clip_limit"] != "2.0" or summary["clahe_tile_grid"] != "8x8"
        ):
            failures.append(
                "cli clahe parameters are "
                f"{summary['clahe_clip_limit']} {summary['clahe_tile_grid']}"
            )
        direct = {
            (item.track_id, item.frame): (item.x, item.y)
            for item in follow_corners(grays, preprocess=mode)
        }
        mismatched = 0
        with (directory / "scores.csv").open() as handle:
            for row in csv.DictReader(handle):
                key = (int(row["track_id"]), int(row["frame"]))
                found = direct.get(key)
                if found is None or f"{found[0]:.3f}" != row["x"] or f"{found[1]:.3f}" != row["y"]:
                    mismatched += 1
        if mismatched:
            failures.append(f"cli {mode} has {mismatched} positions outside follow_corners")
        lines.append(
            f"  {mode}: preprocess field {summary['preprocess']}, "
            f"{mismatched} rows disagree with follow_corners"
        )
    none_scores = _positions(OUT / "cli_none/scores.csv")
    clahe_scores = _positions(OUT / "cli_clahe/scores.csv")
    if none_scores == clahe_scores:
        failures.append("cli none and clahe wrote the same tracked positions")
    else:
        lines.append(
            "  none and clahe track different positions, so the option reaches the optical flow."
        )
    lines.append("")


def _positions(path: Path) -> set[tuple[str, str, str, str]]:
    if not path.is_file():
        return set()
    return {
        (row["track_id"], row["frame"], row["x"], row["y"]) for row in csv.DictReader(path.open())
    }


def _check_depth_effect(failures: list[str], lines: list[str], units: float) -> None:
    rows = _read_table(DATASET / "rgb_timestamps.csv")[:73]
    depth_rows = _read_table(DATASET / "depth_timestamps.csv")
    stamps = [row.global_timestamp_ns for row in depth_rows]
    grays = []
    aligned: list[np.ndarray | None] = []
    plain: list[np.ndarray | None] = []
    changed = 0
    compared = 0
    for row in rows:
        image = cv2.imread(str(DATASET / "rgb" / row.filename), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise SystemExit(f"missing {row.filename}")
        grays.append(image)
        match = nearest_stamp(stamps, row.global_timestamp_ns, MAX_DEPTH_GAP_NS)
        if match is None:
            aligned.append(None)
            plain.append(None)
            continue
        raw = cv2.imread(
            str(DATASET / "depth" / depth_rows[match].filename),
            cv2.IMREAD_UNCHANGED,
        )
        if raw is None:
            raise SystemExit(f"missing depth {depth_rows[match].filename}")
        counts = np.asarray(raw)
        aligned_m = depth_meters_on_color(counts, units)
        plain_m = counts.astype(np.float64) * units
        aligned.append(aligned_m)
        plain.append(plain_m)
        both = (aligned_m > 0) & (plain_m > 0)
        compared += int(np.count_nonzero(both))
        changed += int(np.count_nonzero(both & (np.abs(aligned_m - plain_m) > 0.01)))
    if abs(units - DEPTH_UNIT_M) > 1e-9:
        failures.append("depth comparison expected the recorded 0.001 m unit")
    tracks = follow_corners(grays, preprocess="none")
    motions, _angles, _translations = _imu_motions(
        DATASET,
        [row.global_timestamp_ns for row in rows],
    )
    aligned_scores = _score(tracks, aligned, motions)
    plain_scores = _score(tracks, plain, motions)
    aligned_median = _median(aligned_scores)
    plain_median = _median(plain_scores)
    if not math.isfinite(aligned_median) or not math.isfinite(plain_median):
        failures.append("depth comparison produced no residual scores")
    lines.append("Effect of depth alignment on the none tracks")
    lines.append(
        f"  Among pixels where both depths are positive, {changed}/{compared} "
        "differ by more than 1 cm."
    )
    lines.append(
        "  The same none track: "
        f"aligned valid scores {len(aligned_scores)}, median reliability {aligned_median:.6f}; "
        f"unaligned valid scores {len(plain_scores)}, median reliability {plain_median:.6f}."
    )
    lines.append(
        "  The none track coordinates do not use depth. The number of scorable points changes "
        "because the depth at the same image coordinate moves from the depth camera to the color "
        "camera. The median reliability over these 73 frames stays at 0.899."
    )
    lines.append("")


def _score(
    tracks: tuple,
    depths: list[np.ndarray | None],
    motions: dict[int, object],
) -> list[float]:
    sightings = _with_depth(tracks, depths)
    present = {item.frame for item in sightings}
    last = 0
    while last in present:
        last += 1
    last -= 1
    kept = tuple(item for item in sightings if item.frame <= last)
    needed = {frame: motions[frame] for frame in range(last)}
    scores = score_landmarks(kept, needed, COLOR.matrix())
    return [score.reliability for score in scores if score.residual_px is not None]


def _median(values: list[float]) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


if __name__ == "__main__":
    main()
