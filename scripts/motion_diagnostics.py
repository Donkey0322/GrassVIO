"""Raw per-pair motion comparisons for the feature front end.

Two figures, both at the level of a single frame pair rather than a summary:

``simulated``
    Estimated motion against the simulator's known motion, component by
    component, for one recording's combined 6-DoF cell.

``sensitivity``
    The physical recording posed again with each descriptor and several
    PnP-RANSAC reprojection thresholds, to show which choice drives the
    frame-to-frame jitter.

Run with the project virtualenv::

    .venv/bin/python scripts/motion_diagnostics.py --recording 20260926_155419
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_report_figs import (  # noqa: E402
    _load_matrix,
    _load_vec,
    align_depth_to_color,
)

from features.match import read_gray  # noqa: E402
from features.pair_pose import pose_match_list  # noqa: E402
from features.registry import METHOD_COLORS, METHOD_NAMES, match_method  # noqa: E402
from features.selection import select_matches  # noqa: E402
from features.time_pair import (  # noqa: E402
    depth_row_for_rgb,
    imu_rows_by_interval,
    load_stamp_table,
)
from features.types import MatchPair  # noqa: E402
from features.vo import estimate_pose, rotation_angle_deg  # noqa: E402
from imu.calibration import motion_imu_to_color  # noqa: E402
from imu.main import estimate_pairs, write_csv  # noqa: E402
from simulate.camera import COLOR  # noqa: E402

RANSAC_THRESHOLDS_PX = (1.0, 2.0, 4.0, 8.0)
AXIS_NAMES = ("x", "y", "z")


def _rotation_vector_deg(rotation: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(rotation)
    return np.degrees(np.asarray(rvec, dtype=np.float64).ravel())


def _simulated_pairs(cell: Path) -> list[dict[str, object]]:
    """Group the simulator manifest into (source frame, warped frame) pairs."""
    frames = json.loads((cell / "simulation_ground_truth.json").read_text())
    names = {int(path.stem): path.name for path in sorted((cell / "rgb").glob("*.png"))}
    source_index: int | None = None
    pairs: list[dict[str, object]] = []
    for frame in frames:
        index = int(frame["index"])
        if frame.get("source"):
            source_index = index
            continue
        if source_index is None:
            continue
        pairs.append(
            {
                "source_frame": int(frame.get("source_frame", source_index)),
                "image_a": cell / "rgb" / names[source_index],
                "image_b": cell / "rgb" / names[index],
                "depth_a": cell / "depth" / names[source_index],
                "r10": np.asarray(frame["r10"], dtype=float).reshape(3, 3),
                "t10": np.asarray(frame["t10"], dtype=float),
            }
        )
    return pairs


def simulated_figure(
    recording: str,
    output: Path,
    methods: tuple[str, ...] = METHOD_NAMES,
) -> None:
    cell = REPO / "out" / "simulation" / "combined" / recording
    pairs = _simulated_pairs(cell)
    if not pairs:
        raise SystemExit(f"no simulated pairs under {cell}")
    camera_matrix = COLOR.matrix().astype(np.float64)
    truth_rvec = _rotation_vector_deg(pairs[0]["r10"])
    truth_t = pairs[0]["t10"]

    source_frames = [pair["source_frame"] for pair in pairs]
    estimates: dict[str, dict[str, list[float | None]]] = {
        method: {"rvec": [], "t": []} for method in methods
    }
    for pair in pairs:
        image_a = read_gray(pair["image_a"])
        image_b = read_gray(pair["image_b"])
        depth_a = cv2.imread(str(pair["depth_a"]), cv2.IMREAD_UNCHANGED)
        for method in methods:
            matched = match_method(method, image_a, image_b)
            kept = select_matches(matched["matches"]).ratio_kept
            estimate = estimate_pose(kept, depth_a, camera_matrix)
            if estimate.rotation is None or estimate.translation is None:
                estimates[method]["rvec"].append(None)
                estimates[method]["t"].append(None)
                continue
            estimates[method]["rvec"].append(_rotation_vector_deg(estimate.rotation))
            estimates[method]["t"].append(np.asarray(estimate.translation).ravel())

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
    for axis, name in enumerate(AXIS_NAMES):
        axes[0, axis].axhline(truth_rvec[axis], color="0.3", ls="--", lw=1.2, label="truth")
        axes[1, axis].axhline(truth_t[axis], color="0.3", ls="--", lw=1.2, label="truth")
        for method in methods:
            rvecs = estimates[method]["rvec"]
            ts = estimates[method]["t"]
            rotation = [None if v is None else v[axis] for v in rvecs]
            translation = [None if v is None else v[axis] for v in ts]
            axes[0, axis].plot(
                source_frames, rotation, ".-", ms=3, lw=1, color=METHOD_COLORS[method], label=method
            )
            axes[1, axis].plot(
                source_frames,
                translation,
                ".-",
                ms=3,
                lw=1,
                color=METHOD_COLORS[method],
                label=method,
            )
        axes[0, axis].set_title(f"Rotation {name}")
        axes[0, axis].set_ylabel("deg")
        axes[1, axis].set_title(f"Translation {name}")
        axes[1, axis].set_ylabel("m")
        axes[1, axis].set_xlabel("source frame")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle(
        f"Simulated combined motion, {recording}: estimate vs known motion ({len(pairs)} pairs)",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")
    for method in methods:
        rvecs = [v for v in estimates[method]["rvec"] if v is not None]
        ts = [v for v in estimates[method]["t"] if v is not None]
        if not rvecs:
            print(f"{method}: no pose on any pair")
            continue
        rotation_gap = np.median(np.abs(np.asarray(rvecs) - truth_rvec), axis=0)
        translation_gap = np.median(np.abs(np.asarray(ts) - truth_t), axis=0)
        print(
            f"{method}: posed {len(rvecs)}/{len(pairs)}; "
            f"median |rotation| xyz {rotation_gap.round(3).tolist()} deg; "
            f"median |translation| xyz {translation_gap.round(4).tolist()} m"
        )


@dataclass(frozen=True)
class PreparedPair:
    """One RGB pair after timestamp pairing. ``skip`` is empty when it can be posed."""

    index: int
    source_name: str
    target_name: str
    t0_ns: int
    t1_ns: int
    depth: np.ndarray | None
    skip: str
    imu_rotation: np.ndarray | None
    imu_translation: np.ndarray | None


@dataclass(frozen=True)
class VisualPose:
    status: str
    ratio_matches: int
    with_depth: int
    inliers: int
    rotation: np.ndarray | None
    translation: np.ndarray | None

    @property
    def inlier_rate(self) -> float | None:
        if self.status != "success" or self.with_depth == 0:
            return None
        return self.inliers / self.with_depth


def write_fresh_imu(dataset: Path, path: Path) -> list[dict[str, str]]:
    """Integrate the current Basic method from gyro and accel.

    This does not read ``imu_motion.csv``. A file already at ``path`` is replaced.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, estimate_pairs(dataset, "basic"))
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "generator": "imu.basic.Basic",
                "inputs": ["gyro.csv", "accel.csv", "rgb_timestamps.csv"],
                "ignored": "imu_motion.csv",
                "convention": "P1 = R10 @ P0 + t10",
                "r10": "transpose of the body-to-start gyro rotation",
                "t10": "-R10 @ position, position in the start frame",
                "initial_velocity_m_s": [0.0, 0.0, 0.0],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {path}")
    return load_stamp_table(path)


def legacy_imu_rows(dataset: Path) -> list[dict[str, str]]:
    """Read a stored ``imu_motion.csv``. Callers must label it as the old convention."""
    path = dataset / "imu_motion.csv"
    if not path.is_file():
        raise FileNotFoundError(f"legacy IMU file not found: {path}")
    return load_stamp_table(path)


def _aligned_depth(cache: dict[str, np.ndarray | None], path: Path) -> np.ndarray | None:
    key = str(path)
    if key not in cache:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        cache[key] = None if raw is None else align_depth_to_color(raw)
    return cache[key]


def _depth_for_source(
    dataset: Path,
    source: dict[str, str],
    depth_rows: list[dict[str, str]],
    depth_mode: str,
    cache: dict[str, np.ndarray | None],
) -> tuple[np.ndarray | None, str]:
    if depth_mode == "filename":
        image = _aligned_depth(cache, dataset / "depth" / source["filename"])
        return (image, "") if image is not None else (None, "missing_depth")
    if depth_mode != "nearest":
        raise ValueError(f"unknown depth pairing {depth_mode!r}")
    partner = depth_row_for_rgb(depth_rows, int(source["global_timestamp_ns"]))
    if partner is None:
        return None, "depth_gap"
    image = _aligned_depth(cache, dataset / "depth" / partner[0]["filename"])
    return (image, "") if image is not None else (None, "missing_depth")


def prepare_pairs(
    dataset: Path,
    imu_rows: list[dict[str, str]],
    depth_mode: str = "nearest",
) -> list[PreparedPair]:
    """Pair each RGB step with depth and with the IMU row for both endpoints."""
    frames = load_stamp_table(dataset / "rgb_timestamps.csv")
    depth_rows = load_stamp_table(dataset / "depth_timestamps.csv")
    imu_by_time = imu_rows_by_interval(imu_rows)
    cache: dict[str, np.ndarray | None] = {}
    prepared: list[PreparedPair] = []
    for index in range(len(frames) - 1):
        source = frames[index]
        target = frames[index + 1]
        t0_ns = int(source["global_timestamp_ns"])
        t1_ns = int(target["global_timestamp_ns"])
        row = imu_by_time.get((t0_ns, t1_ns))
        skip = ""
        rotation: np.ndarray | None = None
        translation: np.ndarray | None = None
        if row is None:
            skip = "no_imu_interval"
        elif int(row["gyro_samples"]) == 0 or int(row["accel_samples"]) == 0:
            skip = "no_imu_coverage"
        else:
            rotation_imu, translation_imu = motion_imu_to_color(
                _load_matrix(row, "r10_"), _load_vec(row, "t10_")
            )
            rotation = np.asarray(rotation_imu, dtype=np.float64)
            translation = np.asarray(translation_imu, dtype=np.float64).ravel()
        depth: np.ndarray | None = None
        if not skip:
            depth, skip = _depth_for_source(dataset, source, depth_rows, depth_mode, cache)
        prepared.append(
            PreparedPair(
                index,
                source["filename"],
                target["filename"],
                t0_ns,
                t1_ns,
                depth,
                skip,
                rotation,
                translation,
            )
        )
    return prepared


def skip_counts(pairs: list[PreparedPair]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for pair in pairs:
        if pair.skip:
            counts[pair.skip] = counts.get(pair.skip, 0) + 1
    return counts


def write_skips(path: Path, pairs: list[PreparedPair]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("pair_index", "t0_ns", "t1_ns", "source", "target", "reason")
        )
        writer.writeheader()
        for pair in pairs:
            if not pair.skip:
                continue
            writer.writerow(
                {
                    "pair_index": pair.index,
                    "t0_ns": pair.t0_ns,
                    "t1_ns": pair.t1_ns,
                    "source": pair.source_name,
                    "target": pair.target_name,
                    "reason": pair.skip,
                }
            )
    print(f"wrote {path}")


def pose_matches(
    matches: tuple[MatchPair, ...],
    depth: np.ndarray,
    ransac_px: float,
) -> VisualPose:
    """Pose one match list. Depth is already aligned onto the color image."""
    estimate = pose_match_list(matches, depth, ransac_px)
    status = "success" if estimate.rotation is not None else "pose_failed"
    return VisualPose(
        status,
        estimate.matches,
        estimate.with_depth,
        estimate.inliers,
        None if estimate.rotation is None else np.asarray(estimate.rotation, dtype=np.float64),
        None
        if estimate.translation is None
        else np.asarray(estimate.translation, dtype=np.float64).ravel(),
    )


def match_pair(dataset: Path, pair: PreparedPair, method: str) -> tuple[MatchPair, ...]:
    image_a = read_gray(dataset / "rgb" / pair.source_name)
    image_b = read_gray(dataset / "rgb" / pair.target_name)
    return select_matches(match_method(method, image_a, image_b)["matches"]).ratio_kept


def _physical_series(
    dataset: Path,
    method: str,
    ransac_px: float,
    imu_rows: list[dict[str, str]],
    depth_mode: str = "nearest",
) -> tuple[list[int], list[np.ndarray], list[np.ndarray]]:
    indices: list[int] = []
    rvecs: list[np.ndarray] = []
    translations: list[np.ndarray] = []
    for pair in prepare_pairs(dataset, imu_rows, depth_mode):
        if pair.skip or pair.depth is None:
            continue
        pose = pose_matches(match_pair(dataset, pair, method), pair.depth, ransac_px)
        if pose.rotation is None or pose.translation is None:
            continue
        indices.append(pair.index)
        rvecs.append(_rotation_vector_deg(pose.rotation))
        translations.append(pose.translation)
    return indices, rvecs, translations


def _imu_reference(
    imu_rows: list[dict[str, str]],
    frames: list[dict[str, str]],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Color-frame IMU motion keyed by RGB pair index, matched on both timestamps."""
    by_time = imu_rows_by_interval(imu_rows)
    reference: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for index in range(len(frames) - 1):
        key = (
            int(frames[index]["global_timestamp_ns"]),
            int(frames[index + 1]["global_timestamp_ns"]),
        )
        row = by_time.get(key)
        if row is None or int(row["gyro_samples"]) == 0 or int(row["accel_samples"]) == 0:
            continue
        rotation, translation = motion_imu_to_color(
            _load_matrix(row, "r10_"), _load_vec(row, "t10_")
        )
        reference[index] = (
            _rotation_vector_deg(rotation),
            np.asarray(translation, dtype=np.float64).ravel(),
        )
    return reference


def sensitivity_figure(
    dataset: Path,
    output: Path,
    imu_rows: list[dict[str, str]],
) -> None:
    """Jitter and IMU agreement for each descriptor and RANSAC threshold.

    Jitter is the median absolute change between consecutive pairs. On a clip
    with smooth camera motion a stable estimator keeps it small.
    """
    frames = load_stamp_table(dataset / "rgb_timestamps.csv")
    reference = _imu_reference(imu_rows, frames)
    posed: dict[str, list[int]] = {method: [] for method in METHOD_NAMES}
    jitter_t: dict[str, list[float]] = {method: [] for method in METHOD_NAMES}
    jitter_r: dict[str, list[float]] = {method: [] for method in METHOD_NAMES}
    gap_t: dict[str, list[float]] = {method: [] for method in METHOD_NAMES}
    gap_r: dict[str, list[float]] = {method: [] for method in METHOD_NAMES}

    for method in METHOD_NAMES:
        for ransac_px in RANSAC_THRESHOLDS_PX:
            indices, rvecs, ts = _physical_series(dataset, method, ransac_px, imu_rows, "nearest")
            posed[method].append(len(indices))
            if len(indices) < 3:
                jitter_t[method].append(np.nan)
                jitter_r[method].append(np.nan)
                gap_t[method].append(np.nan)
                gap_r[method].append(np.nan)
                continue
            translations = np.asarray(ts)
            rotations = np.asarray(rvecs)
            jitter_t[method].append(float(np.median(np.abs(np.diff(translations, axis=0)))))
            jitter_r[method].append(float(np.median(np.abs(np.diff(rotations, axis=0)))))
            imu_t = np.asarray([reference[i][1] for i in indices])
            imu_r = np.asarray([reference[i][0] for i in indices])
            gap_t[method].append(float(np.median(np.abs(translations - imu_t))))
            gap_r[method].append(float(np.median(np.abs(rotations - imu_r))))

    x = np.asarray(RANSAC_THRESHOLDS_PX)
    panels = (
        ("Frame-to-frame jitter, translation", jitter_t, "m"),
        ("Frame-to-frame jitter, rotation", jitter_r, "deg"),
        ("Gap to IMU, translation", gap_t, "m"),
        ("Gap to IMU, rotation", gap_r, "deg"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    for axis, (title, values, unit) in zip(axes.ravel(), panels, strict=True):
        for method in METHOD_NAMES:
            axis.plot(x, values[method], "o-", ms=4, color=METHOD_COLORS[method], label=method)
        axis.set_title(title)
        axis.set_ylabel(unit)
        axis.set_xscale("log", base=2)
        axis.set_xticks(x)
        axis.set_xticklabels([f"{v:g}" for v in x])
        axis.set_xlabel("PnP-RANSAC reprojection threshold (px)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Descriptor and RANSAC sensitivity on {dataset.name}", y=1.02)
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")
    for method in METHOD_NAMES:
        for index, ransac_px in enumerate(RANSAC_THRESHOLDS_PX):
            print(
                f"{method} @ {ransac_px:g} px: posed {posed[method][index]}; "
                f"jitter t {jitter_t[method][index]:.4f} m, r {jitter_r[method][index]:.3f} deg; "
                f"gap t {gap_t[method][index]:.4f} m, r {gap_r[method][index]:.3f} deg"
            )


def overlap_figure(
    dataset: Path,
    output: Path,
    ransac_px: float = 2.0,
    methods: tuple[str, ...] = METHOD_NAMES,
    imu_rows: list[dict[str, str]] | None = None,
) -> None:
    """One row per descriptor: magnitudes plus a direction-sensitive rotation panel.

    Depth is the frame nearest in ``global_timestamp_ns``, aligned onto RGB once.
    IMU rows are the current Basic integration unless ``imu_rows`` is passed.
    The third column is the angle of ``R_visual @ R_imu.T``. It stays large when
    the two rotations are transposes of each other, even if their angles match.
    """
    if imu_rows is None:
        imu_rows = write_fresh_imu(dataset, output.with_name("imu_motion_basic.csv"))
    prepared = prepare_pairs(dataset, imu_rows, "nearest")
    write_skips(output.with_name("skipped_pairs.csv"), prepared)
    counts = skip_counts(prepared)
    if counts:
        summary = ", ".join(f"{name} {count}" for name, count in sorted(counts.items()))
        print(f"skipped pairs: {summary}")
    else:
        print("skipped pairs: 0")
    fig, axes = plt.subplots(
        len(methods), 3, figsize=(14, 2.4 * len(methods)), sharex=True, sharey="col"
    )
    if len(methods) == 1:
        axes = np.asarray([axes])
    for row, method in enumerate(methods):
        indices: list[int] = []
        visual_angle: list[float] = []
        visual_trans: list[float] = []
        imu_angle: list[float] = []
        imu_trans: list[float] = []
        discrepancy: list[float] = []
        for pair in prepared:
            if pair.skip or pair.depth is None:
                continue
            if pair.imu_rotation is None or pair.imu_translation is None:
                continue
            pose = pose_matches(match_pair(dataset, pair, method), pair.depth, ransac_px)
            if pose.rotation is None or pose.translation is None:
                continue
            indices.append(pair.index)
            visual_angle.append(float(np.linalg.norm(_rotation_vector_deg(pose.rotation))))
            visual_trans.append(float(np.linalg.norm(pose.translation)))
            imu_angle.append(float(np.linalg.norm(_rotation_vector_deg(pair.imu_rotation))))
            imu_trans.append(float(np.linalg.norm(pair.imu_translation)))
            discrepancy.append(rotation_angle_deg(pose.rotation @ pair.imu_rotation.T))
        index = np.asarray(indices)
        color = METHOD_COLORS[method]
        axes[row, 0].plot(index, imu_angle, "o-", ms=3, color="#2563eb", label="IMU")
        axes[row, 0].plot(index, visual_angle, "s-", ms=3, color=color, label=method)
        axes[row, 0].set_ylabel("deg")
        axes[row, 0].set_title(f"{method} rotation magnitude")
        axes[row, 1].plot(index, discrepancy, "s-", ms=3, color=color, label=method)
        axes[row, 1].set_ylabel("deg")
        axes[row, 1].set_title(f"{method} rotation discrepancy")
        axes[row, 2].plot(index, imu_trans, "o-", ms=3, color="#2563eb", label="IMU")
        axes[row, 2].plot(index, visual_trans, "s-", ms=3, color=color, label=method)
        axes[row, 2].set_ylabel("m")
        axes[row, 2].set_title(f"{method} translation")
        axes[row, 0].legend(fontsize=8)
        print(f"{method}: posed {len(indices)}")
    for column in range(3):
        axes[-1, column].set_xlabel("frame pair index")
    fig.suptitle(
        f"IMU vs each descriptor on {dataset.name} "
        f"(nearest depth, fresh Basic, RANSAC {ransac_px:g} px)",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", default="20260926_155419")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=REPO / "docs")
    parser.add_argument(
        "--only",
        choices=("simulated", "simulated-no-orb", "sensitivity", "overlap", "overlap-no-orb"),
        default=None,
        help="Draw one figure instead of both",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    dataset = args.dataset or (REPO / "out" / "source" / args.recording)
    args.out.mkdir(parents=True, exist_ok=True)
    physical = args.only in (None, "sensitivity", "overlap", "overlap-no-orb")
    imu_rows = write_fresh_imu(dataset, args.out / "imu_motion_basic.csv") if physical else None
    if args.only in (None, "simulated"):
        simulated_figure(args.recording, args.out / "motion_simulated_raw.png")
    if args.only in (None, "simulated-no-orb"):
        simulated_figure(
            args.recording,
            args.out / "motion_simulated_no_orb.png",
            methods=tuple(method for method in METHOD_NAMES if method != "orb"),
        )
    if imu_rows is not None and args.only in (None, "sensitivity"):
        sensitivity_figure(dataset, args.out / "motion_sensitivity.png", imu_rows)
    if imu_rows is not None and args.only in (None, "overlap"):
        overlap_figure(dataset, args.out / "motion_overlap.png", imu_rows=imu_rows)
    if imu_rows is not None and args.only in (None, "overlap-no-orb"):
        overlap_figure(
            dataset,
            args.out / "motion_overlap_no_orb.png",
            methods=tuple(method for method in METHOD_NAMES if method != "orb"),
            imu_rows=imu_rows,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
