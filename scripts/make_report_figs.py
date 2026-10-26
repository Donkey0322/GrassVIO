"""Generate the IMU vs visual-motion comparison figure for the report.

Run with a Python that has numpy, OpenCV, and matplotlib (the system
interpreter at ``C:\\Python314\\python.exe`` works)::

    python scripts\\make_report_figs.py

This produces ``docs/fig4_imu_vs_vo.png``. See ``scripts/make_report_figs.md``
for how the visual-motion side is computed and how to plug in a teammate's
visual-motion output.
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
DEPTH_SCALE = 0.001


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


def _match_orb(gray_a: np.ndarray, gray_b: np.ndarray):
    orb = cv2.ORB_create(nfeatures=1000)
    keypoints_a, descriptors_a = orb.detectAndCompute(gray_a, None)
    keypoints_b, descriptors_b = orb.detectAndCompute(gray_b, None)
    if descriptors_a is None or descriptors_b is None:
        return [], []
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    matches = [pair[0] for pair in raw if len(pair) == 2 and pair[0].distance < 0.8 * pair[1].distance]
    return keypoints_a, keypoints_b, matches


def _visual_motion(
    dataset: Path,
    index_a: int,
    index_b: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Local PnP-RANSAC fallback for the visual side of the comparison."""
    frames = _frame_rows(dataset)
    image_a = cv2.imread(str(dataset / "rgb" / frames[index_a]["filename"]), cv2.IMREAD_GRAYSCALE)
    image_b = cv2.imread(str(dataset / "rgb" / frames[index_b]["filename"]), cv2.IMREAD_GRAYSCALE)
    depth_a = cv2.imread(
        str(dataset / "depth" / frames[index_a]["filename"]), cv2.IMREAD_UNCHANGED
    )
    if image_a is None or image_b is None or depth_a is None:
        return None
    keypoints_a, keypoints_b, matches = _match_orb(image_a, image_b)
    if len(matches) < 8:
        return None

    points_3d: list[list[float]] = []
    points_2d: list[list[float]] = []
    kinv = np.linalg.inv(COLOR_K)
    height, width = depth_a.shape[:2]
    for match in matches:
        u0, v0 = keypoints_a[match.queryIdx].pt
        u1, v1 = keypoints_b[match.trainIdx].pt
        row = int(round(v0))
        col = int(round(u0))
        if not (0 <= row < height and 0 <= col < width):
            continue
        z_m = float(depth_a[row, col]) * DEPTH_SCALE
        if z_m <= 0.01 or z_m > 5.0:
            continue
        point = z_m * (kinv @ np.array([u0, v0, 1.0]))
        points_3d.append(point.tolist())
        points_2d.append([u1, v1])

    if len(points_3d) < 8:
        return None
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        np.asarray(points_3d, dtype=np.float32),
        np.asarray(points_2d, dtype=np.float32),
        COLOR_K,
        None,
        flags=cv2.SOLVEPNP_ITERATIVE,
        reprojectionError=2.0,
        confidence=0.99,
    )
    if not success or inliers is None or len(inliers) < 6:
        return None
    r10, _ = cv2.Rodrigues(rvec)
    return r10, tvec.ravel()


def fig4(
    dataset: Path | None = None,
    output: Path | None = None,
) -> None:
    # To plug in a teammate's visual-motion output, replace ``_visual_motion``
    # with a reader for a per-pair (R10, t10) CSV in the same convention
    # ``P1 = R10 P0 + t10`` (t10 in frame 1, color frame).
    sys.path.insert(0, str(SRC))
    from imu.calibration import motion_imu_to_color

    recording = dataset or (REPO / "dataset" / "20260926_155419")
    imu_rows = _imu_rows(recording)

    pair_indices: list[int] = []
    imu_angle: list[float] = []
    vo_angle: list[float] = []
    imu_trans: list[float] = []
    vo_trans: list[float] = []
    residual_angle: list[float] = []
    residual_trans: list[float] = []

    for pair_index in range(len(imu_rows)):
        row = imu_rows[pair_index]
        if int(row["gyro_samples"]) == 0 or int(row["accel_samples"]) == 0:
            continue
        r_imu = _load_matrix(row, "r10_")
        t_imu = _load_vec(row, "t10_")
        r_imu, t_imu = motion_imu_to_color(r_imu, t_imu)

        visual = _visual_motion(recording, pair_index, pair_index + 1)
        if visual is None:
            continue
        r_vo, t_vo = visual

        pair_indices.append(pair_index)
        imu_angle.append(rotation_angle_deg(r_imu))
        vo_angle.append(rotation_angle_deg(r_vo))
        imu_trans.append(float(np.linalg.norm(t_imu)))
        vo_trans.append(float(np.linalg.norm(t_vo)))
        residual_angle.append(rotation_error_deg(r_imu, r_vo))
        residual_trans.append(float(np.linalg.norm(t_imu - t_vo)))

    pair_indices = np.asarray(pair_indices)
    imu_angle = np.asarray(imu_angle)
    vo_angle = np.asarray(vo_angle)
    imu_trans = np.asarray(imu_trans)
    vo_trans = np.asarray(vo_trans)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    axes[0, 0].plot(pair_indices, imu_angle, "o-", ms=3, label="IMU")
    axes[0, 0].plot(pair_indices, vo_angle, "s-", ms=3, label="visual (PnP)")
    axes[0, 0].set_xlabel("frame pair index")
    axes[0, 0].set_ylabel("rotation angle (deg)")
    axes[0, 0].set_title("Rotation magnitude")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(pair_indices, imu_trans, "o-", ms=3, label="IMU")
    axes[0, 1].plot(pair_indices, vo_trans, "s-", ms=3, label="visual (PnP)")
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
        f"IMU vs visual motion on physical recording 20260926_155419 "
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
            f"pairs with a pose: {len(pair_indices)} / {len(imu_rows)}; "
            f"median angular residual {np.median(residual_angle):.3f} deg; "
            f"median translation residual {np.median(residual_trans):.4f} m"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=REPO / "dataset" / "20260926_155419")
    parser.add_argument("--out", type=Path, default=DOCS / "fig4_imu_vs_vo.png")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    fig4(args.dataset, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
