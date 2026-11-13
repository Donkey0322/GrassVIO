"""Generate the IMU vs visual-motion comparison figure for the report.

Run with a Python that has numpy, OpenCV, and matplotlib (the system
interpreter at ``C:\\Python314\\python.exe`` works)::

    python scripts\\make_report_figs.py

This produces ``docs/fig4_imu_vs_vo.png``. The visual side is the feature
front end's ORB two-frame pose. See ``scripts/make_report_figs.md``.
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
DOCS = REPO / "docs"
SRC = REPO / "src"

COLOR_K = np.array(
    [
        [385.30450439, 0.0, 323.05462646],
        [0.0, 384.56600952, 250.53097534],
        [0.0, 0.0, 1.0],
    ],
    dtype=float,
)
# Inverse Brown–Conrady coefficients of the color camera, in RealSense order.
COLOR_DISTORTION = np.array(
    [-0.05659976601600647, 0.062003184109926224, -0.00023453561880160123, 0.0005962998257018626, -0.019542405381798744],
    dtype=float,
)
def _load_matrix(row: dict[str, str], prefix: str) -> np.ndarray:
    return np.array(
        [[float(row[f"{prefix}{i}{j}"]) for j in range(3)] for i in range(3)]
    )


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

    The recording stores ``Depth_0``, whose pixels are not the color camera's
    pixels. Each valid depth is lifted with the depth intrinsics, moved by
    ``DEPTH_TO_COLOR``, and written as color-camera Z in millimeters. Closer
    points overwrite farther ones. Pixels with no depth stay 0.
    """
    sys.path.insert(0, str(SRC))
    from simulate.camera import COLOR, DEPTH, DEPTH_SCALE, DEPTH_TO_COLOR

    depth_m = np.asarray(depth_mm, dtype=np.float64) * DEPTH_SCALE
    vs, us = np.nonzero(depth_m > 0.05)
    aligned = np.zeros((COLOR.height, COLOR.width), dtype=np.float64)
    if len(us) == 0:
        return aligned
    z = depth_m[vs, us]
    points = np.column_stack(
        ((us - DEPTH.cx) / DEPTH.fx * z, (vs - DEPTH.cy) / DEPTH.fy * z, z)
    )
    color_points = points @ DEPTH_TO_COLOR[:3, :3].T + DEPTH_TO_COLOR[:3, 3]
    zc = color_points[:, 2]
    keep = zc > 0.05
    color_points = color_points[keep]
    zc = zc[keep]
    x = color_points[:, 0] / zc
    y = color_points[:, 1] / zc
    r2 = x * x + y * y
    k1, k2, p1, p2, k3 = COLOR_DISTORTION
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    x = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    y = y * radial + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
    ui = np.rint(COLOR.fx * x + COLOR.cx).astype(np.int32)
    vi = np.rint(COLOR.fy * y + COLOR.cy).astype(np.int32)
    inside = (ui >= 0) & (ui < COLOR.width) & (vi >= 0) & (vi < COLOR.height)
    ui, vi, zc = ui[inside], vi[inside], zc[inside]
    order = np.argsort(-zc)
    aligned[vi[order], ui[order]] = zc[order] / DEPTH_SCALE
    return aligned


def _visual_motion(
    dataset: Path,
    index_a: int,
    index_b: int,
    method: str = "orb",
) -> tuple[np.ndarray, np.ndarray] | None:
    """Two-frame pose from the feature front end.

    ORB, mutual nearest neighbor, Lowe ratio 0.8, then EPnP-RANSAC on the
    ratio-test matches that have valid depth. Depth is aligned from the depth
    camera onto the color image first. Same convention as the IMU side:
    ``P1 = R10 P0 + t10``, with ``t10`` in meters in the color frame.
    """
    sys.path.insert(0, str(SRC))
    from features.registry import match_method
    from features.selection import select_matches
    from features.vo import estimate_pose

    frames = _frame_rows(dataset)
    image_a = cv2.imread(str(dataset / "rgb" / frames[index_a]["filename"]), cv2.IMREAD_GRAYSCALE)
    image_b = cv2.imread(str(dataset / "rgb" / frames[index_b]["filename"]), cv2.IMREAD_GRAYSCALE)
    depth_a = cv2.imread(
        str(dataset / "depth" / frames[index_a]["filename"]), cv2.IMREAD_UNCHANGED
    )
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

    imu_rows = _imu_rows(recording)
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
    for pair_index, row in enumerate(imu_rows):
        if int(row["gyro_samples"]) == 0 or int(row["accel_samples"]) == 0:
            continue
        r_imu, t_imu = motion_imu_to_color(
            _load_matrix(row, "r10_"), _load_vec(row, "t10_")
        )
        visual = _visual_motion(recording, pair_index, pair_index + 1, method)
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
        "IMU vs visual components, color frame "
        f"({len(index)} pairs with a pose)",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")
    for axis, name in enumerate(names):
        rotation_gap = np.median(np.abs(compared["imu_rvec"][:, axis] - compared["vo_rvec"][:, axis]))
        translation_gap = np.median(np.abs(compared["imu_t"][:, axis] - compared["vo_t"][:, axis]))
        print(f"{name}: median |rotation| {rotation_gap:.3f} deg; median |translation| {translation_gap:.4f} m")


def fig4(
    dataset: Path | None = None,
    output: Path | None = None,
    method: str = "orb",
) -> None:
    recording = dataset or (REPO / "dataset" / "20260926_155419")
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
    output_path = output or (DOCS / "fig4_imu_vs_vo.png")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output_path}")
    if len(pair_indices):
        print(
            f"pairs with a pose: {len(pair_indices)} / {n_imu}; "
            f"median angular residual {np.median(residual_angle):.3f} deg; "
            f"median translation residual {np.median(residual_trans):.4f} m"
        )
    component_path = output_path.with_stem(
        output_path.stem.replace("fig4_imu_vs_vo", "fig4_components")
    )
    _plot_components(compared, component_path, method)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=REPO / "dataset" / "20260926_155419")
    parser.add_argument("--out", type=Path, default=DOCS / "fig4_imu_vs_vo.png")
    parser.add_argument("--method", default="orb", choices=["orb", "sift", "hog", "bfm"])
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    fig4(args.dataset, args.out, args.method)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
