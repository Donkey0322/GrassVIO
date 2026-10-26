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
import json
import sys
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
    COLOR_K,
    _frame_rows,
    _imu_rows,
    _load_matrix,
    _load_vec,
    align_depth_to_color,
)

from features.match import read_gray  # noqa: E402
from features.registry import METHOD_COLORS, METHOD_NAMES, match_method  # noqa: E402
from features.selection import select_matches  # noqa: E402
from features.vo import estimate_pose  # noqa: E402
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


def _physical_series(
    dataset: Path, method: str, ransac_px: float
) -> tuple[list[int], list[np.ndarray], list[np.ndarray]]:
    frames = _frame_rows(dataset)
    rows = _imu_rows(dataset)
    indices: list[int] = []
    rvecs: list[np.ndarray] = []
    ts: list[np.ndarray] = []
    for pair_index, row in enumerate(rows):
        if int(row["gyro_samples"]) == 0 or int(row["accel_samples"]) == 0:
            continue
        image_a = read_gray(dataset / "rgb" / frames[pair_index]["filename"])
        image_b = read_gray(dataset / "rgb" / frames[pair_index + 1]["filename"])
        depth_a = cv2.imread(
            str(dataset / "depth" / frames[pair_index]["filename"]), cv2.IMREAD_UNCHANGED
        )
        if depth_a is None:
            continue
        matched = match_method(method, image_a, image_b)
        kept = select_matches(matched["matches"]).ratio_kept
        estimate = estimate_pose(kept, align_depth_to_color(depth_a), COLOR_K, ransac_px=ransac_px)
        if estimate.rotation is None or estimate.translation is None:
            continue
        indices.append(pair_index)
        rvecs.append(_rotation_vector_deg(estimate.rotation))
        ts.append(np.asarray(estimate.translation).ravel())
    return indices, rvecs, ts


def _imu_reference(dataset: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    from imu.calibration import motion_imu_to_color

    reference: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for pair_index, row in enumerate(_imu_rows(dataset)):
        if int(row["gyro_samples"]) == 0 or int(row["accel_samples"]) == 0:
            continue
        r_imu, t_imu = motion_imu_to_color(_load_matrix(row, "r10_"), _load_vec(row, "t10_"))
        reference[pair_index] = (_rotation_vector_deg(r_imu), np.asarray(t_imu).ravel())
    return reference


def sensitivity_figure(dataset: Path, output: Path) -> None:
    """Jitter and IMU agreement for each descriptor and RANSAC threshold.

    Jitter is the median absolute change between consecutive pairs. On a clip
    with smooth camera motion a stable estimator keeps it small.
    """
    reference = _imu_reference(dataset)
    posed: dict[str, list[int]] = {method: [] for method in METHOD_NAMES}
    jitter_t: dict[str, list[float]] = {method: [] for method in METHOD_NAMES}
    jitter_r: dict[str, list[float]] = {method: [] for method in METHOD_NAMES}
    gap_t: dict[str, list[float]] = {method: [] for method in METHOD_NAMES}
    gap_r: dict[str, list[float]] = {method: [] for method in METHOD_NAMES}

    for method in METHOD_NAMES:
        for ransac_px in RANSAC_THRESHOLDS_PX:
            indices, rvecs, ts = _physical_series(dataset, method, ransac_px)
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
    for axis, (title, values, unit) in zip(axes.ravel(), panels):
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
) -> None:
    """One row per descriptor: IMU and that descriptor on the same axes.

    Rotation is the angle of the rotation vector. Translation is its length.
    The RANSAC threshold is the study default, 2 px. Columns share a y-axis
    so the rows can be compared.
    """
    reference = _imu_reference(dataset)
    fig, axes = plt.subplots(
        len(methods), 2, figsize=(11, 2.4 * len(methods)), sharex=True, sharey="col"
    )
    if len(methods) == 1:
        axes = np.asarray([axes])
    for row, method in enumerate(methods):
        indices, rvecs, ts = _physical_series(dataset, method, ransac_px)
        index = np.asarray(indices)
        visual_angle = np.linalg.norm(np.asarray(rvecs), axis=1)
        visual_trans = np.linalg.norm(np.asarray(ts), axis=1)
        imu_angle = np.asarray([float(np.linalg.norm(reference[i][0])) for i in indices])
        imu_trans = np.asarray([float(np.linalg.norm(reference[i][1])) for i in indices])
        color = METHOD_COLORS[method]
        axes[row, 0].plot(index, imu_angle, "o-", ms=3, color="#2563eb", label="IMU")
        axes[row, 0].plot(index, visual_angle, "s-", ms=3, color=color, label=method)
        axes[row, 0].set_ylabel("deg")
        axes[row, 0].set_title(f"{method} rotation")
        axes[row, 1].plot(index, imu_trans, "o-", ms=3, color="#2563eb", label="IMU")
        axes[row, 1].plot(index, visual_trans, "s-", ms=3, color=color, label=method)
        axes[row, 1].set_ylabel("m")
        axes[row, 1].set_title(f"{method} translation")
        axes[row, 0].legend(fontsize=8)
        print(f"{method}: posed {len(indices)}")
    axes[-1, 0].set_xlabel("frame pair index")
    axes[-1, 1].set_xlabel("frame pair index")
    fig.suptitle(
        f"IMU vs each descriptor on {dataset.name} (RANSAC {ransac_px:g} px)",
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
    if args.only in (None, "simulated"):
        simulated_figure(args.recording, args.out / "motion_simulated_raw.png")
    if args.only in (None, "simulated-no-orb"):
        simulated_figure(
            args.recording,
            args.out / "motion_simulated_no_orb.png",
            methods=tuple(method for method in METHOD_NAMES if method != "orb"),
        )
    if args.only in (None, "sensitivity"):
        sensitivity_figure(dataset, args.out / "motion_sensitivity.png")
    if args.only in (None, "overlap"):
        overlap_figure(dataset, args.out / "motion_overlap.png")
    if args.only in (None, "overlap-no-orb"):
        overlap_figure(
            dataset,
            args.out / "motion_overlap_no_orb.png",
            methods=tuple(method for method in METHOD_NAMES if method != "orb"),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
