"""Audit the IMU-versus-descriptor overlap plot on one recording.

Reproduces ``motion_diagnostics.overlap_figure`` without changing it, then
reruns the same RGB pairs and descriptor matches with two depth pairings:

* filename: source depth is the depth image with the RGB filename
* nearest: source depth is the depth row nearest in ``global_timestamp_ns``

Both runs remap depth onto the color image once. The RANSAC threshold stays
2 px. Loop closing is out of scope.

    .venv/bin/python scripts/audit_motion_overlap.py
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

from make_report_figs import COLOR_K, align_depth_to_color  # noqa: E402
from motion_diagnostics import overlap_figure  # noqa: E402
from tests.test_vo import _matches  # noqa: E402

from features.match import read_gray  # noqa: E402
from features.registry import METHOD_COLORS, METHOD_NAMES, match_method  # noqa: E402
from features.selection import select_matches  # noqa: E402
from features.time_pair import (  # noqa: E402
    depth_pairing_summary,
    depth_row_for_rgb,
    imu_rows_by_interval,
    load_stamp_table,
    stamp_ns,
)
from features.vo import (  # noqa: E402
    DEPTH_UNIT_M,
    MIN_DEPTH_M,
    MIN_POINTS,
    RANSAC_ITERATIONS,
    RANSAC_PX,
    backproject,
    bilinear_depth,
    estimate_pose,
    pose_error,
    rotation_angle_deg,
)
from imu.calibration import motion_imu_to_color  # noqa: E402
from simulate.camera import COLOR  # noqa: E402
from simulate.transform import euler_rotation  # noqa: E402

MODES = ("filename", "nearest")
AXES = ("x", "y", "z")


@dataclass(frozen=True)
class SolvedPose:
    ratio_matches: int
    with_depth: int
    inliers: int
    reached_ransac: bool
    rotation: np.ndarray | None
    translation: np.ndarray | None
    status: str

    @property
    def inlier_rate(self) -> float | None:
        if not self.reached_ransac or self.with_depth == 0:
            return None
        return self.inliers / self.with_depth


def _rotation_vector_deg(rotation: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(rotation)
    return np.degrees(np.asarray(rvec, dtype=np.float64).ravel())


def _load_matrix(row: dict[str, str], prefix: str) -> np.ndarray:
    return np.array([[float(row[f"{prefix}{i}{j}"]) for j in range(3)] for i in range(3)])


def _load_vec(row: dict[str, str], prefix: str) -> np.ndarray:
    return np.array([float(row[f"{prefix}{axis}"]) for axis in "xyz"], dtype=np.float64)


def camera_displacement(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Camera-center step in the previous frame when ``P_next = R @ P_prev + t``."""
    return -rotation.T @ np.asarray(translation, dtype=np.float64).ravel()


def solve_pose(
    matches: tuple[object, ...],
    depth_mm: np.ndarray,
    camera_matrix: np.ndarray,
    ransac_px: float,
) -> SolvedPose:
    """Same solver settings as ``features.vo.estimate_pose``.

    ``estimate_pose`` stores 0 inliers when RANSAC returns fewer than 6.
    This keeps that raw count and still refines a successful pose the same way.
    """
    typed = tuple(matches)
    count = len(typed)
    if count < MIN_POINTS:
        return SolvedPose(count, 0, 0, False, None, None, "too_few_matches")
    p0 = np.array([(m["x_a"], m["y_a"]) for m in typed], dtype=np.float64)
    p1 = np.array([(m["x_b"], m["y_b"]) for m in typed], dtype=np.float64)
    depth_m = bilinear_depth(depth_mm.astype(np.float64) * DEPTH_UNIT_M, p0)
    valid = np.flatnonzero(np.isfinite(depth_m) & (depth_m > MIN_DEPTH_M))
    if len(valid) < MIN_POINTS:
        return SolvedPose(count, int(len(valid)), 0, False, None, None, "too_few_depth")
    object_points = backproject(p0[valid], depth_m[valid], camera_matrix)
    found, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points,
        p1[valid],
        camera_matrix,
        None,
        flags=cv2.SOLVEPNP_EPNP,
        reprojectionError=ransac_px,
        confidence=0.999,
        iterationsCount=RANSAC_ITERATIONS,
    )
    raw = 0 if inliers is None else int(len(np.asarray(inliers).ravel()))
    if not found or inliers is None or raw < MIN_POINTS:
        return SolvedPose(count, int(len(valid)), raw, True, None, None, "ransac_failed")
    keep = np.asarray(inliers, dtype=np.intp).ravel()
    _, rvec, tvec = cv2.solvePnP(
        object_points[keep],
        p1[valid[keep]],
        camera_matrix,
        None,
        rvec,
        tvec,
        True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    rotation, _ = cv2.Rodrigues(rvec)
    translation = np.asarray(tvec, dtype=np.float64).ravel()
    return SolvedPose(
        count,
        int(len(valid)),
        raw,
        True,
        np.asarray(rotation, dtype=np.float64),
        translation,
        "success",
    )


def _aligned_depth(cache: dict[str, np.ndarray | None], path: Path) -> np.ndarray | None:
    key = str(path)
    if key not in cache:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        cache[key] = None if raw is None else align_depth_to_color(raw)
    return cache[key]


def _fmt(value: float | None, digits: int) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.median(values))


def _synthetic_cases() -> list[dict[str, object]]:
    """Planar fixture from ``tests/test_vo.py``: pure rotation, translation, both."""
    rotation = euler_rotation((2.0, -3.0, 5.0))
    translation = np.array([0.04, -0.02, 0.06], dtype=np.float64)
    depth = np.full((480, 640), 1000, dtype=np.uint16)
    camera = COLOR.matrix().astype(np.float64)
    cases = (
        ("pure_rotation", rotation, np.zeros(3)),
        ("pure_translation", np.eye(3), translation),
        ("combined", rotation, translation),
    )
    rows: list[dict[str, object]] = []
    for name, rotation_gt, translation_gt in cases:
        estimate = estimate_pose(
            tuple(_matches(rotation_gt, translation_gt, camera)),
            depth,
            camera,
        )
        error = pose_error(estimate, rotation_gt, translation_gt)
        if estimate.rotation is None or estimate.translation is None or error is None:
            rows.append({"case": name, "status": "failed"})
            continue
        center_gt = camera_displacement(rotation_gt, translation_gt)
        center_est = camera_displacement(estimate.rotation, estimate.translation)
        signed = center_est - center_gt
        rows.append(
            {
                "case": name,
                "status": "success",
                "rotation_error_deg": error.rotation_deg,
                "translation_error_m": error.translation_m,
                "t_norm_gt": float(np.linalg.norm(translation_gt)),
                "t_norm_est": float(np.linalg.norm(estimate.translation)),
                "center_norm_gt": float(np.linalg.norm(center_gt)),
                "center_norm_est": float(np.linalg.norm(center_est)),
                "signed_dx_m": float(signed[0]),
                "signed_dy_m": float(signed[1]),
                "signed_dz_m": float(signed[2]),
                "signed_norm_m": float(np.linalg.norm(signed)),
            }
        )
    return rows


def _imu_reference(
    row: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rotation, translation = motion_imu_to_color(_load_matrix(row, "r10_"), _load_vec(row, "t10_"))
    translation = np.asarray(translation, dtype=np.float64).ravel()
    center = camera_displacement(rotation, translation)
    return np.asarray(rotation, dtype=np.float64), translation, center


def _write_overlap(
    title: str,
    methods: tuple[str, ...],
    series: dict[str, list[tuple[int, np.ndarray, np.ndarray]]],
    imu: dict[int, tuple[np.ndarray, np.ndarray]],
    output: Path,
) -> None:
    fig, axes = plt.subplots(
        len(methods), 2, figsize=(11, 2.4 * len(methods)), sharex=True, sharey="col"
    )
    if len(methods) == 1:
        axes = np.asarray([axes])
    for row, method in enumerate(methods):
        posed = series[method]
        index = np.asarray([item[0] for item in posed])
        visual_angle = np.asarray([float(np.linalg.norm(item[1])) for item in posed])
        visual_trans = np.asarray([float(np.linalg.norm(item[2])) for item in posed])
        imu_angle = np.asarray(
            [float(np.linalg.norm(_rotation_vector_deg(imu[i][0]))) for i in index]
        )
        imu_trans = np.asarray([float(np.linalg.norm(imu[i][1])) for i in index])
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
    axes[-1, 0].set_xlabel("frame pair index")
    axes[-1, 1].set_xlabel("frame pair index")
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


def _cell(text: str) -> str:
    return text if text else "—"


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines.extend("| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows)
    return lines


def _inlier_summary(rows: list[dict[str, object]], method: str, mode: str) -> dict[str, object]:
    chosen = [row for row in rows if row["method"] == method and row["depth_mode"] == mode]
    rates = [float(row["inlier_rate"]) for row in chosen if row["inlier_rate"] != ""]
    return {
        "pairs": len(chosen),
        "success": sum(row["pose_status"] == "success" for row in chosen),
        "ransac_failed": sum(row["pose_status"] == "ransac_failed" for row in chosen),
        "too_few_matches": sum(row["pose_status"] == "too_few_matches" for row in chosen),
        "too_few_depth": sum(row["pose_status"] == "too_few_depth" for row in chosen),
        "missing_depth": sum(row["pose_status"] == "missing_depth" for row in chosen),
        "median_rate": _median(rates),
        "above_50": sum(rate > 0.5 for rate in rates),
        "at_or_below_50": sum(rate <= 0.5 for rate in rates),
    }


def _both_success(
    rows: list[dict[str, object]], method: str
) -> list[tuple[dict[str, object], dict[str, object]]]:
    filename = {
        int(row["pair_index"]): row
        for row in rows
        if (
            row["method"] == method
            and row["depth_mode"] == "filename"
            and row["pose_status"] == "success"
        )
    }
    nearest = {
        int(row["pair_index"]): row
        for row in rows
        if (
            row["method"] == method
            and row["depth_mode"] == "nearest"
            and row["pose_status"] == "success"
        )
    }
    shared = sorted(set(filename) & set(nearest))
    return [(filename[index], nearest[index]) for index in shared]


def _float_row(row: dict[str, object], key: str) -> float:
    return float(row[key])


def _write_report(
    path: Path,
    recording: str,
    pairing: dict[str, float | int],
    covered: int,
    filename_median_ms: float,
    nearest_median_ms: float,
    one_frame_late: int,
    imu_rows: int,
    rgb_pairs: int,
    same_index_imu: int,
    imu_mismatches: list[str],
    rows: list[dict[str, object]],
    synthetic: list[dict[str, object]],
) -> None:
    methods = tuple(dict.fromkeys(str(row["method"]) for row in rows))
    lines = [
        "# IMU versus descriptor overlap audit",
        "",
        f"Recording `{recording}`. This pass compares per-pair translation, RANSAC",
        "inlier rate, and rotation/translation discrepancy. Loop closing is out of scope.",
        "The original `scripts/motion_diagnostics.py` plot code was not modified, and",
        "`docs/motion_overlap.png` was not overwritten.",
        "",
        "## Reproduction",
        "",
        "The original figure is `motion_overlap.png` (all four descriptors) and",
        "`motion_overlap_no_orb.png`. Both were drawn by `overlap_figure` with the",
        "default 2 px RANSAC threshold and same-filename depth. Condition A below",
        "uses that same depth pairing on one shared set of descriptor matches.",
        "Condition B changes only the depth frame. OpenCV RANSAC is not seeded, so",
        "the reproduced PNG and the condition-A CSV are separate draws.",
        "",
        "## Depth timing",
        "",
        "Source depth is aligned onto the color image with `align_depth_to_color`",
        "exactly once in each run. Descriptor settings and the 2 px threshold are fixed.",
        "",
        f"All RGB frames: same-filename median gap {pairing['same_index_median_ms']:.3f} ms,",
        f"nearest-timestamp median gap {pairing['nearest_median_ms']:.3f} ms,",
        f"{int(pairing['nearest_within_max_gap'])} of {int(pairing['rgb_frames'])} RGB frames",
        f"inside the {pairing['max_gap_ms']:.0f} ms limit",
        f"({int(pairing['depth_frames'])} depth frames).",
        "",
        f"IMU-covered pairs: {covered}. Same-filename median gap {filename_median_ms:.3f} ms;",
        f"nearest-timestamp median gap {nearest_median_ms:.3f} ms.",
        f"{one_frame_late} of those pairs use a same-filename depth index exactly one",
        "frame after the nearest-timestamp depth index.",
        "",
        "## IMU timestamp check",
        "",
        f"`imu_motion.csv` has {imu_rows} rows and the RGB table has {rgb_pairs} adjacent pairs.",
        f"{same_index_imu} IMU rows have `t0_ns` and `t1_ns` equal to both RGB endpoints",
        "at the same row index. The overlap plot indexes IMU rows that way.",
        "This audit also looks the row up by `(t0_ns, t1_ns)`.",
    ]
    if imu_mismatches:
        lines.append("")
        lines.append("Mismatches:")
        lines.extend(f"- {item}" for item in imu_mismatches)
    else:
        lines.append("No same-index IMU timestamp mismatch was found.")
    lines.extend(
        [
            "",
            "A pair is covered when that timestamp lookup finds a row with at least one",
            "gyro sample and one accelerometer sample inside the interval. Pairs outside",
            "that coverage are omitted here, matching the original plot.",
            "",
            "## Pose successes and failures",
            "",
            "Success means PnP-RANSAC returned at least 6 inliers and the iterative",
            "refinement ran. The inlier rate is those inliers divided by the matches",
            "that had valid source depth and were sent to RANSAC. Pairs that never",
            "reach RANSAC are counted apart from pairs that reach it and fail.",
            "",
        ]
    )
    status_rows: list[list[str]] = []
    for method in methods:
        for mode in MODES:
            item = _inlier_summary(rows, method, mode)
            never = (
                int(item["too_few_matches"])
                + int(item["too_few_depth"])
                + int(item["missing_depth"])
            )
            status_rows.append(
                [
                    method,
                    mode,
                    str(item["success"]),
                    str(item["ransac_failed"]),
                    str(never),
                    _fmt(item["median_rate"], 3) if isinstance(item["median_rate"], float) else "",
                    str(item["above_50"]),
                    str(item["at_or_below_50"]),
                ]
            )
    lines.extend(
        _md_table(
            [
                "method",
                "depth",
                "success",
                "RANSAC fail",
                "never reached",
                "median inlier rate",
                ">50%",
                "<=50%",
            ],
            status_rows,
        )
    )
    lines.extend(
        [
            "",
            "The median and the 50% counts use only pairs that reached RANSAC.",
            "",
            "## How much the depth timestamp changes the discrepancy",
            "",
            "On pairs that succeed in both conditions, the discrepancy is visual minus IMU.",
            "Rotation discrepancy is the angle of `R_visual @ R_imu.T`. Translation",
            "magnitude discrepancy is `abs(||t_visual|| - ||t_imu||)`, which is what the",
            "overlap plot can show. Vector discrepancy is `||t_visual - t_imu||`.",
            "`A vs B` is the motion between the two visual poses, not versus the IMU.",
            "",
        ]
    )
    change_rows: list[list[str]] = []
    for method in methods:
        paired = _both_success(rows, method)
        only_a = _inlier_summary(rows, method, "filename")["success"]
        only_b = _inlier_summary(rows, method, "nearest")["success"]
        mag_a = [_float_row(a, "t_magnitude_discrepancy_m") for a, _b in paired]
        mag_b = [_float_row(b, "t_magnitude_discrepancy_m") for _a, b in paired]
        rot_a = [_float_row(a, "rotation_discrepancy_deg") for a, _b in paired]
        rot_b = [_float_row(b, "rotation_discrepancy_deg") for _a, b in paired]
        vec_a = [_float_row(a, "t_vector_discrepancy_m") for a, _b in paired]
        vec_b = [_float_row(b, "t_vector_discrepancy_m") for _a, b in paired]
        moved = [abs(_float_row(a, "t_norm_m") - _float_row(b, "t_norm_m")) for a, b in paired]
        change_rows.append(
            [
                method,
                str(len(paired)),
                f"{int(only_a) - len(paired)} / {int(only_b) - len(paired)}",
                _fmt(_median(mag_a), 4),
                _fmt(_median(mag_b), 4),
                _fmt(_median(rot_a), 3),
                _fmt(_median(rot_b), 3),
                _fmt(_median(vec_a), 4),
                _fmt(_median(vec_b), 4),
                _fmt(_median(moved), 4),
            ]
        )
        median_a = _median(mag_a)
        median_b = _median(mag_b)
        if median_a is not None and median_b is not None:
            delta_mm = (median_b - median_a) * 1e3
            direction = "smaller" if delta_mm < 0 else "larger"
            lines.append(
                f"`{method}`: nearest-timestamp depth makes the median translation-magnitude "
                f"discrepancy {abs(delta_mm):.2f} mm {direction} "
                f"({median_a * 1e3:.2f} mm to {median_b * 1e3:.2f} mm) "
                f"on {len(paired)} pairs that succeed in both runs."
            )
        inverse = [_float_row(b, "rotation_inverse_discrepancy_deg") for _a, b in paired]
        direct = _median(rot_b)
        flipped = _median(inverse)
        if direct is not None and flipped is not None:
            lines.append(
                f"`{method}` nearest depth: median angle of `R_visual @ R_imu.T` is "
                f"{direct:.3f} deg; median angle of `R_visual @ R_imu` is {flipped:.3f} deg. "
                "The second compares the visual rotation with the transpose of the IMU rotation."
            )
        if paired:
            ranked = sorted(
                (
                    (
                        _float_row(a, "t_vector_discrepancy_m")
                        - _float_row(b, "t_vector_discrepancy_m"),
                        int(a["pair_index"]),
                        _float_row(a, "t_vector_discrepancy_m"),
                        _float_row(b, "t_vector_discrepancy_m"),
                    )
                    for a, b in paired
                )
            )
            improved = ranked[-1]
            regressed = ranked[0]
            lines.append(
                f"`{method}` translation-vector extremes: pair {improved[1]} moves from "
                f"{improved[2] * 1e3:.1f} mm with filename depth to "
                f"{improved[3] * 1e3:.1f} mm with nearest depth; pair {regressed[1]} moves from "
                f"{regressed[2] * 1e3:.1f} mm to {regressed[3] * 1e3:.1f} mm."
            )
    lines.append("")
    lines.extend(
        _md_table(
            [
                "method",
                "both success",
                "A only / B only",
                "median magnitude gap A m",
                "median magnitude gap B m",
                "median rotation A deg",
                "median rotation B deg",
                "median vector gap A m",
                "median vector gap B m",
                "median visual magnitude change m",
            ],
            change_rows,
        )
    )
    lines.extend(["", "## Worst translation pairs", ""])
    lines.append(
        "Worst means the largest `||t_visual - t_imu||` among successful poses. "
        "The magnitude column is the gap drawn by the overlap plot."
    )
    lines.append("")
    worst_rows: list[list[str]] = []
    for method in methods:
        for mode in MODES:
            chosen = [
                row
                for row in rows
                if row["method"] == method
                and row["depth_mode"] == mode
                and row["pose_status"] == "success"
            ]
            chosen.sort(key=lambda row: _float_row(row, "t_vector_discrepancy_m"), reverse=True)
            for row in chosen[:3]:
                worst_rows.append(
                    [
                        method,
                        mode,
                        str(row["pair_index"]),
                        _fmt(_float_row(row, "t_norm_m"), 4),
                        _fmt(_float_row(row, "imu_t_norm_m"), 4),
                        _fmt(_float_row(row, "t_magnitude_discrepancy_m"), 4),
                        _fmt(_float_row(row, "t_vector_discrepancy_m"), 4),
                        _fmt(_float_row(row, "rotation_discrepancy_deg"), 3),
                        _fmt(
                            None if row["inlier_rate"] == "" else float(row["inlier_rate"]),
                            3,
                        ),
                        _fmt(_float_row(row, "depth_gap_ms"), 3),
                    ]
                )
    lines.extend(
        _md_table(
            [
                "method",
                "depth",
                "pair",
                "t magnitude visual m",
                "t magnitude IMU m",
                "magnitude gap m",
                "vector gap m",
                "rot deg",
                "inlier rate",
                "depth gap ms",
            ],
            worst_rows,
        )
    )
    lines.extend(
        [
            "",
            "## Rotation, translation, and the camera center",
            "",
            "Visual PnP and the IMU CSV both use `P_next = R @ P_prev + t`, with `t` in",
            "meters in the destination frame. The camera center's displacement in the",
            "previous frame is `-R.T @ t`. That vector has the same length as `t`, so the",
            "overlap plot's translation magnitudes match either quantity. The plot does",
            "not show the sign or the axis of the translation.",
            "",
            "The synthetic check reuses the planar fixture in `tests/test_vo.py`",
            "(`euler_rotation((2, -3, 5))` degrees, translation `(0.04, -0.02, 0.06)` m,",
            "80 exact matches, depth 1 m). `estimate_pose` is the production function.",
            "Signed error is estimated camera displacement minus the ground-truth",
            "displacement, in the previous camera frame.",
            "",
        ]
    )
    synthetic_rows: list[list[str]] = []
    for item in synthetic:
        if item["status"] != "success":
            synthetic_rows.append([str(item["case"]), "failed", "", "", "", "", "", ""])
            continue
        synthetic_rows.append(
            [
                str(item["case"]),
                "success",
                f"{float(item['rotation_error_deg']):.4f}",
                f"{float(item['signed_dx_m']):.5f}",
                f"{float(item['signed_dy_m']):.5f}",
                f"{float(item['signed_dz_m']):.5f}",
                f"{float(item['signed_norm_m']):.5f}",
                f"{float(item['t_norm_est']):.5f} / {float(item['center_norm_est']):.5f}",
            ]
        )
    lines.extend(
        _md_table(
            [
                "case",
                "status",
                "rotation error deg",
                "signed dx m",
                "signed dy m",
                "signed dz m",
                "signed norm m",
                "t norm / center norm",
            ],
            synthetic_rows,
        )
    )
    lines.extend(
        [
            "",
            "On the real clip there is no motion-capture pose. Visual-versus-IMU numbers",
            "above are discrepancies, not errors against ground truth.",
            "",
            "### IMU reference used by the plot",
            "",
            "`Basic` integrates each RGB pair on its own. Initial velocity is 0 and",
            "initial position is 0. Gravity in the pair's starting IMU frame is the",
            "negated mean specific force over the 0.5 s before `t0`, or the first 10",
            "accelerometer samples when that window is empty. Specific force is rotated",
            "into the start frame, gravity is added, and the result is double-integrated.",
            "The stored translation is `t10 = -R10 @ position`. The CSV is still in the",
            "IMU frame. The plot converts it with `motion_imu_to_color`:",
            "`R_cam = R_CI R10 R_CI.T` and `t_cam = R_CI t10 + (I - R_cam) t_CI`.",
            "That removes the color-to-IMU lever arm. It does not estimate a velocity",
            "carried in from the previous pair, and it does not subtract a separate",
            "gyro bias.",
            "",
            "## Remaining issues",
            "",
            "- The original overlap figure still pairs depth by filename. Condition B",
            "  is the timestamp-paired rerun; it does not replace `overlap_figure`.",
            "- Each IMU pair resets velocity to zero. A walking clip with speed left",
            "  over from the previous frame will disagree in translation even when",
            "  depth is paired correctly.",
            "- Gravity assumes the 0.5 s before the pair is free of linear acceleration.",
            "- The plotted rotation is the angle of the rotation vector. `R` and `R.T`",
            "  have the same angle, so the rotation panel can look aligned while the",
            "  matrices differ by a transpose. On this clip the visual rotation matches",
            "  the transpose of the color-frame IMU rotation much more closely than it",
            "  matches that rotation itself.",
            "- The plotted translation is a magnitude. A large `||t_visual - t_imu||`",
            "  can hide behind a small magnitude gap when the directions differ.",
            "- Inlier rate uses the source-depth matches sent to RANSAC. A high rate",
            "  is not a check against an independent trajectory.",
            "",
            "## Commands",
            "",
            "```bash",
            ".venv/bin/python scripts/motion_diagnostics.py \\",
            "  --recording 20260926_155419 --only overlap \\",
            "  --out out/feature/motion_overlap_audit",
            ".venv/bin/python scripts/motion_diagnostics.py \\",
            "  --recording 20260926_155419 --only overlap-no-orb \\",
            "  --out out/feature/motion_overlap_audit",
            ".venv/bin/python scripts/audit_motion_overlap.py \\",
            "  --dataset out/source/20260926_155419 \\",
            "  --out out/feature/motion_overlap_audit",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")


def _csv_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


def run(dataset: Path, out: Path, reproduce: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if reproduce:
        overlap_figure(dataset, out / "motion_overlap.png")
        overlap_figure(
            dataset,
            out / "motion_overlap_no_orb.png",
            methods=tuple(method for method in METHOD_NAMES if method != "orb"),
        )
    frames = load_stamp_table(dataset / "rgb_timestamps.csv")
    depth_rows = load_stamp_table(dataset / "depth_timestamps.csv")
    imu_rows = load_stamp_table(dataset / "imu_motion.csv")
    pairing = depth_pairing_summary(frames, depth_rows)
    by_time = imu_rows_by_interval(imu_rows)
    depth_cache: dict[str, np.ndarray | None] = {}
    covered_filename_gaps: list[float] = []
    covered_nearest_gaps: list[float] = []
    one_frame_late = 0
    same_index_imu = 0
    imu_mismatches: list[str] = []
    covered_pairs: list[dict[str, object]] = []
    imu_pose: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for pair_index in range(len(frames) - 1):
        source = frames[pair_index]
        target = frames[pair_index + 1]
        key = (stamp_ns(source), stamp_ns(target))
        same_row = imu_rows[pair_index] if pair_index < len(imu_rows) else None
        same_match = (
            same_row is not None
            and int(same_row["t0_ns"]) == key[0]
            and int(same_row["t1_ns"]) == key[1]
        )
        if same_match:
            same_index_imu += 1
        elif same_row is not None:
            imu_mismatches.append(
                f"pair {pair_index}: IMU t0/t1 {same_row['t0_ns']}/{same_row['t1_ns']} "
                f"vs RGB {key[0]}/{key[1]}"
            )
        row = by_time.get(key)
        if row is None or int(row["gyro_samples"]) == 0 or int(row["accel_samples"]) == 0:
            continue
        filename_depth = dataset / "depth" / source["filename"]
        filename_row = next(
            (item for item in depth_rows if item["filename"] == source["filename"]),
            None,
        )
        nearest = depth_row_for_rgb(depth_rows, key[0])
        filename_gap_ms = (
            abs(stamp_ns(filename_row) - key[0]) / 1e6 if filename_row is not None else None
        )
        nearest_gap_ms = None if nearest is None else nearest[1] / 1e6
        filename_index = (
            int(Path(filename_row["filename"]).stem) if filename_row is not None else None
        )
        nearest_index = None if nearest is None else int(Path(nearest[0]["filename"]).stem)
        if (
            filename_index is not None
            and nearest_index is not None
            and filename_index == nearest_index + 1
        ):
            one_frame_late += 1
        if filename_gap_ms is not None:
            covered_filename_gaps.append(filename_gap_ms)
        if nearest_gap_ms is not None:
            covered_nearest_gaps.append(nearest_gap_ms)
        rotation, translation, _center = _imu_reference(row)
        imu_pose[pair_index] = (rotation, translation)
        covered_pairs.append(
            {
                "pair_index": pair_index,
                "source_frame": int(source["index"]) if "index" in source else pair_index,
                "target_frame": int(target["index"]) if "index" in target else pair_index + 1,
                "source_stamp_ns": key[0],
                "target_stamp_ns": key[1],
                "imu_t0_ns": int(row["t0_ns"]),
                "imu_t1_ns": int(row["t1_ns"]),
                "gyro_samples": int(row["gyro_samples"]),
                "accel_samples": int(row["accel_samples"]),
                "filename_depth": filename_depth,
                "filename_depth_name": source["filename"] if filename_row is not None else "",
                "nearest_depth_name": "" if nearest is None else nearest[0]["filename"],
                "nearest_depth": (
                    None if nearest is None else dataset / "depth" / nearest[0]["filename"]
                ),
                "filename_gap_ms": filename_gap_ms,
                "nearest_gap_ms": nearest_gap_ms,
                "imu_rotation": rotation,
                "imu_translation": translation,
            }
        )

    print(
        f"IMU-covered pairs: {len(covered_pairs)}; "
        f"filename median {statistics.median(covered_filename_gaps):.3f} ms; "
        f"nearest median {statistics.median(covered_nearest_gaps):.3f} ms; "
        f"one frame late: {one_frame_late}"
    )
    synthetic = _synthetic_cases()
    for item in synthetic:
        if item["status"] != "success":
            print(f"synthetic {item['case']}: failed")
            continue
        print(
            f"synthetic {item['case']}: rotation {float(item['rotation_error_deg']):.4f} deg; "
            f"signed center {float(item['signed_norm_m']):.5f} m"
        )

    no_orb = tuple(method for method in METHOD_NAMES if method != "orb")
    series: dict[tuple[str, str], list[tuple[int, np.ndarray, np.ndarray]]] = {
        (mode, method): [] for mode in MODES for method in METHOD_NAMES
    }
    csv_rows: list[dict[str, object]] = []
    for method in METHOD_NAMES:
        print(f"matching {method}")
        for pair in covered_pairs:
            image_a = read_gray(dataset / "rgb" / frames[int(pair["pair_index"])]["filename"])
            image_b = read_gray(dataset / "rgb" / frames[int(pair["pair_index"]) + 1]["filename"])
            kept = select_matches(match_method(method, image_a, image_b)["matches"]).ratio_kept
            for mode in MODES:
                if mode == "filename":
                    depth_path = pair["filename_depth"]
                    depth_name = str(pair["filename_depth_name"])
                    depth_gap = pair["filename_gap_ms"]
                else:
                    depth_path = pair["nearest_depth"]
                    depth_name = str(pair["nearest_depth_name"])
                    depth_gap = pair["nearest_gap_ms"]
                solved = SolvedPose(len(kept), 0, 0, False, None, None, "missing_depth")
                if isinstance(depth_path, Path):
                    aligned = _aligned_depth(depth_cache, depth_path)
                    if aligned is not None:
                        solved = solve_pose(kept, aligned, COLOR_K, RANSAC_PX)
                record = _record(method, mode, pair, depth_name, depth_gap, solved)
                csv_rows.append(record)
                if solved.rotation is not None and solved.translation is not None:
                    series[(mode, method)].append(
                        (
                            int(pair["pair_index"]),
                            _rotation_vector_deg(solved.rotation),
                            solved.translation,
                        )
                    )
        filename_count = len(series[("filename", method)])
        nearest_count = len(series[("nearest", method)])
        print(f"{method}: filename posed {filename_count}, nearest posed {nearest_count}")

    fieldnames = list(csv_rows[0])
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow({key: _csv_value(row[key]) for key in fieldnames})
    print(f"wrote {out / 'pairs.csv'}")

    for mode, label in (
        ("filename", "same-filename depth"),
        ("nearest", "nearest-timestamp depth"),
    ):
        posed = {method: series[(mode, method)] for method in METHOD_NAMES}
        _write_overlap(
            f"IMU vs each descriptor on {dataset.name}, {label} (RANSAC {RANSAC_PX:g} px)",
            METHOD_NAMES,
            posed,
            imu_pose,
            out / f"motion_overlap_{mode}.png",
        )
        _write_overlap(
            f"IMU vs each descriptor on {dataset.name}, {label}, no ORB (RANSAC {RANSAC_PX:g} px)",
            no_orb,
            {method: posed[method] for method in no_orb},
            imu_pose,
            out / f"motion_overlap_no_orb_{mode}.png",
        )
    _write_report(
        out / "report.md",
        dataset.name,
        pairing,
        len(covered_pairs),
        float(statistics.median(covered_filename_gaps)),
        float(statistics.median(covered_nearest_gaps)),
        one_frame_late,
        len(imu_rows),
        len(frames) - 1,
        same_index_imu,
        imu_mismatches,
        csv_rows,
        synthetic,
    )
    commands = out / "commands.sh"
    commands.write_text(
        "\n".join(
            [
                "#!/bin/sh",
                f"cd {REPO}",
                ".venv/bin/python scripts/motion_diagnostics.py \\",
                "  --recording 20260926_155419 --only overlap \\",
                "  --out out/feature/motion_overlap_audit",
                ".venv/bin/python scripts/motion_diagnostics.py \\",
                "  --recording 20260926_155419 --only overlap-no-orb \\",
                "  --out out/feature/motion_overlap_audit",
                ".venv/bin/python scripts/audit_motion_overlap.py \\",
                "  --dataset out/source/20260926_155419 \\",
                "  --out out/feature/motion_overlap_audit",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"wrote {commands}")


def _record(
    method: str,
    mode: str,
    pair: dict[str, object],
    depth_name: str,
    depth_gap: object,
    solved: SolvedPose,
) -> dict[str, object]:
    rotation = pair["imu_rotation"]
    translation = pair["imu_translation"]
    assert isinstance(rotation, np.ndarray)
    assert isinstance(translation, np.ndarray)
    imu_rvec = _rotation_vector_deg(rotation)
    record: dict[str, object] = {
        "method": method,
        "depth_mode": mode,
        "pair_index": pair["pair_index"],
        "source_frame": pair["source_frame"],
        "target_frame": pair["target_frame"],
        "source_stamp_ns": pair["source_stamp_ns"],
        "target_stamp_ns": pair["target_stamp_ns"],
        "imu_t0_ns": pair["imu_t0_ns"],
        "imu_t1_ns": pair["imu_t1_ns"],
        "gyro_samples": pair["gyro_samples"],
        "accel_samples": pair["accel_samples"],
        "depth_filename": depth_name,
        "depth_gap_ms": "" if depth_gap is None else float(depth_gap),
        "filename_gap_ms": pair["filename_gap_ms"],
        "nearest_gap_ms": pair["nearest_gap_ms"],
        "ratio_matches": solved.ratio_matches,
        "with_depth": solved.with_depth,
        "inliers": solved.inliers,
        "inlier_rate": "" if solved.inlier_rate is None else solved.inlier_rate,
        "reached_ransac": "yes" if solved.reached_ransac else "no",
        "pose_status": solved.status,
        "ransac_px": RANSAC_PX,
    }
    if solved.rotation is None or solved.translation is None:
        record.update(
            {
                "rotation_angle_deg": "",
                "t_x_m": "",
                "t_y_m": "",
                "t_z_m": "",
                "t_norm_m": "",
                "center_x_m": "",
                "center_y_m": "",
                "center_z_m": "",
                "rotation_discrepancy_deg": "",
                "rotation_inverse_discrepancy_deg": "",
                "t_vector_discrepancy_m": "",
                "t_magnitude_discrepancy_m": "",
                "center_discrepancy_m": "",
            }
        )
    else:
        center = camera_displacement(solved.rotation, solved.translation)
        imu_center = camera_displacement(rotation, translation)
        record.update(
            {
                "rotation_angle_deg": rotation_angle_deg(solved.rotation),
                "t_x_m": float(solved.translation[0]),
                "t_y_m": float(solved.translation[1]),
                "t_z_m": float(solved.translation[2]),
                "t_norm_m": float(np.linalg.norm(solved.translation)),
                "center_x_m": float(center[0]),
                "center_y_m": float(center[1]),
                "center_z_m": float(center[2]),
                "rotation_discrepancy_deg": rotation_angle_deg(solved.rotation @ rotation.T),
                "rotation_inverse_discrepancy_deg": rotation_angle_deg(solved.rotation @ rotation),
                "t_vector_discrepancy_m": float(np.linalg.norm(solved.translation - translation)),
                "t_magnitude_discrepancy_m": abs(
                    float(np.linalg.norm(solved.translation) - np.linalg.norm(translation))
                ),
                "center_discrepancy_m": float(np.linalg.norm(center - imu_center)),
            }
        )
    for axis, name in enumerate(AXES):
        record[f"imu_rvec_{name}_deg"] = float(imu_rvec[axis])
        record[f"imu_t_{name}_m"] = float(translation[axis])
    record["imu_t_norm_m"] = float(np.linalg.norm(translation))
    record["imu_rotation_angle_deg"] = rotation_angle_deg(rotation)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO / "out" / "source" / "20260926_155419",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "out" / "feature" / "motion_overlap_audit",
    )
    parser.add_argument(
        "--skip-reproduce",
        action="store_true",
        help="Skip redrawing the original overlap figures",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    run(args.dataset, args.out, reproduce=not args.skip_reproduce)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
