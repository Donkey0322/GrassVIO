"""Generate the IMU vs visual-motion comparison figure for the report.

Run with a Python that has numpy, OpenCV, and matplotlib (the system
interpreter at ``C:\\Python314\\python.exe`` works)::

    python scripts\\make_report_figs.py

The corrected figure is written under ``out/experiments/fig4/``.
``docs/fig4_imu_vs_vo.png`` is the historical figure, which paired depth by
filename order and IMU by row number. See ``scripts/make_report_figs.md``.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"

COLOR_K = np.array(
    [
        [385.30450439, 0.0, 323.05462646],
        [0.0, 384.56600952, 250.53097534],
        [0.0, 0.0, 1.0],
    ],
    dtype=float,
)


def _load_matrix(row: dict[str, str], prefix: str) -> np.ndarray:
    return np.array([[float(row[f"{prefix}{i}{j}"]) for j in range(3)] for i in range(3)])


def _load_vec(row: dict[str, str], prefix: str) -> np.ndarray:
    return np.array([float(row[f"{prefix}{x}"]) for x in "xyz"])


def rotation_error_deg(r_est: np.ndarray, r_gt: np.ndarray) -> float:
    delta = r_est.T @ r_gt
    cosine = (np.trace(delta) - 1.0) / 2.0
    cosine = min(1.0, max(-1.0, float(cosine)))
    return math.degrees(math.acos(cosine))


def rotation_angle_deg(r: np.ndarray) -> float:
    cosine = (np.trace(r) - 1.0) / 2.0
    cosine = min(1.0, max(-1.0, float(cosine)))
    return math.degrees(math.acos(cosine))


def _imu_rows(dataset: Path) -> list[dict[str, str]]:
    with (dataset / "imu_motion.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def _frame_rows(dataset: Path) -> list[dict[str, str]]:
    with (dataset / "rgb_timestamps.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def align_depth_to_color(depth_mm: np.ndarray) -> np.ndarray:
    """Reproject a depth-camera image onto the color image.

    Shared with the trajectory entry through
    ``features.depth_align.align_depth_to_color``.
    """
    sys.path.insert(0, str(SRC))
    from features.depth_align import align_depth_to_color as align

    return align(depth_mm)


def _visual_motion(
    dataset: Path,
    source: dict[str, str],
    target: dict[str, str],
    depth_rows: list[dict[str, str]],
    method: str = "orb",
) -> tuple[np.ndarray, np.ndarray] | None:
    """Two-frame pose from the feature front end.

    Mutual nearest neighbor, Lowe ratio 0.8, then EPnP-RANSAC on the
    ratio-test matches that have valid depth. Depth is the depth frame whose
    ``global_timestamp_ns`` is nearest to the source RGB timestamp, then
    aligned onto the color image. ``method`` selects the descriptor.
    Same convention as the IMU side:
    ``P1 = R10 P0 + t10``, with ``t10`` in meters in the color frame.
    """
    sys.path.insert(0, str(SRC))
    from features.registry import match_method
    from features.selection import select_matches
    from features.time_pair import depth_row_for_rgb
    from features.vo import estimate_pose

    partner = depth_row_for_rgb(depth_rows, int(source["global_timestamp_ns"]))
    if partner is None:
        return None
    depth_row, _gap_ns = partner
    image_a = cv2.imread(str(dataset / "rgb" / source["filename"]), cv2.IMREAD_GRAYSCALE)
    image_b = cv2.imread(str(dataset / "rgb" / target["filename"]), cv2.IMREAD_GRAYSCALE)
    depth_a = cv2.imread(str(dataset / "depth" / depth_row["filename"]), cv2.IMREAD_UNCHANGED)
    if image_a is None or image_b is None or depth_a is None:
        return None
    depth_a = align_depth_to_color(depth_a)
    matched = match_method(method, image_a, image_b)
    kept = select_matches(matched["matches"]).ratio_kept
    estimate = estimate_pose(kept, depth_a, COLOR_K)
    if not estimate.ok or estimate.rotation is None or estimate.translation is None:
        return None
    return estimate.rotation, estimate.translation


def _rotation_vector_deg(rotation: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(rotation)
    return np.degrees(np.asarray(rvec, dtype=np.float64).ravel())


def _compare_pairs(recording: Path, method: str) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(SRC))
    from imu.calibration import motion_imu_to_color

    sys.path.insert(0, str(SRC))
    from features.time_pair import depth_pairing_summary, imu_rows_by_interval, load_stamp_table

    imu_rows = _imu_rows(recording)
    frames = _frame_rows(recording)
    depth_rows = load_stamp_table(recording / "depth_timestamps.csv")
    imu_by_time = imu_rows_by_interval(imu_rows)
    pairing = depth_pairing_summary(frames, depth_rows)
    kept: dict[str, list[float] | list[list[float]]] = {
        "index": [],
        "imu_angle": [],
        "vo_angle": [],
        "imu_trans": [],
        "vo_trans": [],
        "residual_angle": [],
        "residual_trans": [],
        "imu_rvec": [],
        "vo_rvec": [],
        "imu_t": [],
        "vo_t": [],
    }
    imu_matched = 0
    for pair_index in range(len(frames) - 1):
        source = frames[pair_index]
        target = frames[pair_index + 1]
        row = imu_by_time.get(
            (int(source["global_timestamp_ns"]), int(target["global_timestamp_ns"]))
        )
        if row is None:
            continue
        imu_matched += 1
        if int(row["gyro_samples"]) == 0 or int(row["accel_samples"]) == 0:
            continue
        r_imu, t_imu = motion_imu_to_color(_load_matrix(row, "r10_"), _load_vec(row, "t10_"))
        visual = _visual_motion(recording, source, target, depth_rows, method)
        if visual is None:
            continue
        r_vo, t_vo = visual
        kept["index"].append(pair_index)
        kept["imu_angle"].append(rotation_angle_deg(r_imu))
        kept["vo_angle"].append(rotation_angle_deg(r_vo))
        kept["imu_trans"].append(float(np.linalg.norm(t_imu)))
        kept["vo_trans"].append(float(np.linalg.norm(t_vo)))
        kept["residual_angle"].append(rotation_error_deg(r_imu, r_vo))
        kept["residual_trans"].append(float(np.linalg.norm(t_imu - t_vo)))
        kept["imu_rvec"].append(_rotation_vector_deg(r_imu).tolist())
        kept["vo_rvec"].append(_rotation_vector_deg(r_vo).tolist())
        kept["imu_t"].append(np.asarray(t_imu, dtype=np.float64).ravel().tolist())
        kept["vo_t"].append(np.asarray(t_vo, dtype=np.float64).ravel().tolist())
    compared = {key: np.asarray(value, dtype=np.float64) for key, value in kept.items()}
    compared["n_imu"] = np.asarray([len(imu_rows)])
    compared["n_imu_matched"] = np.asarray([imu_matched])
    compared["same_index_median_ms"] = np.asarray([pairing["same_index_median_ms"]])
    compared["nearest_median_ms"] = np.asarray([pairing["nearest_median_ms"]])
    compared["nearest_within_max_gap"] = np.asarray([pairing["nearest_within_max_gap"]])
    compared["rgb_frames"] = np.asarray([pairing["rgb_frames"]])
    return compared


def _plot_components(
    compared: dict[str, np.ndarray],
    output: Path,
    method: str,
) -> None:
    index = compared["index"]
    names = ("x", "y", "z")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
    for axis, name in enumerate(names):
        axes[0, axis].plot(index, compared["imu_rvec"][:, axis], "o-", ms=3, label="IMU")
        axes[0, axis].plot(index, compared["vo_rvec"][:, axis], "s-", ms=3, label=f"visual ({method.upper()})")
        axes[0, axis].set_title(f"Rotation {name}")
        axes[0, axis].set_ylabel("deg")
        axes[1, axis].plot(index, compared["imu_t"][:, axis], "o-", ms=3, label="IMU")
        axes[1, axis].plot(index, compared["vo_t"][:, axis], "s-", ms=3, label=f"visual ({method.upper()})")
        axes[1, axis].set_title(f"Translation {name}")
        axes[1, axis].set_ylabel("m")
        axes[1, axis].set_xlabel("frame pair index")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        f"IMU vs visual components, color frame ({len(index)} pairs with a pose)",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")
    for axis, name in enumerate(names):
        rotation_gap = np.median(
            np.abs(compared["imu_rvec"][:, axis] - compared["vo_rvec"][:, axis])
        )
        translation_gap = np.median(np.abs(compared["imu_t"][:, axis] - compared["vo_t"][:, axis]))
        print(
            f"{name}: median |rotation| {rotation_gap:.3f} deg; "
            f"median |translation| {translation_gap:.4f} m"
        )


def fig4(
    dataset: Path | None = None,
    output: Path | None = None,
    method: str = "orb",
) -> None:
    recording = dataset or (REPO / "out" / "source" / "20260926_155419")
    compared = _compare_pairs(recording, method)
    pair_indices = compared["index"]
    imu_angle = compared["imu_angle"]
    vo_angle = compared["vo_angle"]
    imu_trans = compared["imu_trans"]
    vo_trans = compared["vo_trans"]
    residual_angle = compared["residual_angle"]
    residual_trans = compared["residual_trans"]
    n_imu = int(compared["n_imu"][0])

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    axes[0, 0].plot(pair_indices, imu_angle, "o-", ms=3, label="IMU")
    axes[0, 0].plot(pair_indices, vo_angle, "s-", ms=3, label=f"visual ({method.upper()})")
    axes[0, 0].set_xlabel("frame pair index")
    axes[0, 0].set_ylabel("rotation angle (deg)")
    axes[0, 0].set_title("Rotation magnitude")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(pair_indices, imu_trans, "o-", ms=3, label="IMU")
    axes[0, 1].plot(pair_indices, vo_trans, "s-", ms=3, label=f"visual ({method.upper()})")
    axes[0, 1].set_xlabel("frame pair index")
    axes[0, 1].set_ylabel("translation magnitude (m)")
    axes[0, 1].set_title("Translation magnitude")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot(pair_indices, residual_angle, ".-", ms=3)
    axes[1, 0].set_xlabel("frame pair index")
    axes[1, 0].set_ylabel("angular residual (deg)")
    axes[1, 0].set_title("IMU vs visual rotation residual")

    axes[1, 1].plot(pair_indices, residual_trans, ".-", ms=3)
    axes[1, 1].set_xlabel("frame pair index")
    axes[1, 1].set_ylabel("translation residual (m)")
    axes[1, 1].set_title("IMU vs visual translation residual")

    fig.suptitle(
        f"IMU vs visual motion on physical recording {recording.name} "
        f"({len(pair_indices)} pairs with a pose)",
        y=1.01,
    )
    fig.tight_layout()
    output_path = output or (REPO / "out" / "experiments" / "fig4" / "fig4_imu_vs_vo.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output_path}")
    if len(pair_indices):
        print(
            f"pairs with a pose: {len(pair_indices)} / {n_imu}; "
            f"median angular residual {np.median(residual_angle):.3f} deg; "
            f"median translation residual {np.median(residual_trans):.4f} m"
        )
    component_path = output_path.with_name("fig4_components.png")
    _plot_components(compared, component_path, method)
    note = output_path.with_name("pairing.txt")
    note.write_text(
        "\n".join(
            [
                "depth pairing: nearest global_timestamp_ns, not the same filename index",
                "imu pairing: t0_ns/t1_ns of adjacent RGB frames, not imu_motion.csv row order",
                f"rgb_frames: {int(compared['rgb_frames'][0])}",
                f"same_index_median_ms: {float(compared['same_index_median_ms'][0]):.6f}",
                f"nearest_timestamp_median_ms: {float(compared['nearest_median_ms'][0]):.6f}",
                "rgb_frames_with_depth_inside_max_gap: "
                f"{int(compared['nearest_within_max_gap'][0])}",
                f"imu_rows: {n_imu}",
                f"imu_rows_matched_to_rgb_timestamps: {int(compared['n_imu_matched'][0])}",
                f"pairs_with_pose: {len(pair_indices)}",
                "historical figure: docs/fig4_imu_vs_vo.png",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(note.read_text(encoding="utf-8"), end="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO / "out" / "source" / "20260926_155419",
        help="Extracted recording with imu_motion.csv (default: out/source/20260926_155419)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "out" / "experiments" / "fig4" / "fig4_imu_vs_vo.png",
        help="Corrected figure. docs/fig4_imu_vs_vo.png stays the historical index-paired figure.",
    )
    parser.add_argument("--method", default="orb", choices=["orb", "sift", "hog", "bfm"])
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    fig4(args.dataset, args.out, args.method)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
