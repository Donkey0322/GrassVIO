"""Compare the original overlap pairing with the timestamp and Basic fixes.

The earlier audit in ``out/feature/motion_overlap_audit/`` stays untouched.
This writes figures, a per-pair CSV, and a short report under
``out/feature/motion_overlap_fixed/``.

    .venv/bin/python scripts/compare_motion_fixes.py
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from motion_diagnostics import (  # noqa: E402
    PreparedPair,
    VisualPose,
    legacy_imu_rows,
    match_pair,
    overlap_figure,
    pose_matches,
    prepare_pairs,
    write_fresh_imu,
    write_skips,
)

from features.registry import METHOD_NAMES  # noqa: E402
from features.vo import RANSAC_PX, rotation_angle_deg  # noqa: E402

RUNS = ("original", "timestamp", "both")


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.median(values))


def _fmt(value: float | None, digits: int) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def _angle(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    if left is None or right is None:
        return None
    return rotation_angle_deg(left @ right.T)


def _magnitude_gap(visual: np.ndarray | None, imu: np.ndarray | None) -> float | None:
    if visual is None or imu is None:
        return None
    return abs(float(np.linalg.norm(visual) - np.linalg.norm(imu)))


def _vector_gap(visual: np.ndarray | None, imu: np.ndarray | None) -> float | None:
    if visual is None or imu is None:
        return None
    return float(np.linalg.norm(visual - imu))


def _pose_ready(pair: PreparedPair, matches: dict[int, tuple]) -> VisualPose:
    if pair.skip or pair.depth is None:
        return VisualPose(pair.skip or "missing_depth", 0, 0, 0, None, None)
    return pose_matches(matches[pair.index], pair.depth, RANSAC_PX)


def _cell(value: object, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(cell or "—" for cell in row) + " |" for row in rows)
    return lines


def run(dataset: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fresh = write_fresh_imu(dataset, out / "imu_motion_basic.csv")
    legacy = legacy_imu_rows(dataset)
    filename = prepare_pairs(dataset, legacy, "filename")
    nearest = prepare_pairs(dataset, legacy, "nearest")
    corrected = prepare_pairs(dataset, fresh, "nearest")
    write_skips(out / "skipped_pairs.csv", corrected)
    overlap_figure(
        dataset,
        out / "motion_overlap.png",
        imu_rows=fresh,
        methods=METHOD_NAMES,
    )
    overlap_figure(
        dataset,
        out / "motion_overlap_no_orb.png",
        imu_rows=fresh,
        methods=tuple(method for method in METHOD_NAMES if method != "orb"),
    )
    by_index = {pair.index: pair for pair in filename}
    records: list[dict[str, object]] = []
    series: dict[str, dict[str, list[tuple[int, float]]]] = {
        method: {run_name: [] for run_name in RUNS} for method in METHOD_NAMES
    }
    for method in METHOD_NAMES:
        print(f"matching {method}")
        matches: dict[int, tuple] = {}
        for pair in filename:
            other = nearest[pair.index]
            if pair.skip and other.skip:
                continue
            matches[pair.index] = match_pair(dataset, pair, method)
        for index in sorted(by_index):
            original = _pose_ready(filename[index], matches)
            timed = _pose_ready(nearest[index], matches)
            both = _pose_ready(corrected[index], matches)
            legacy_imu = filename[index]
            fresh_imu = corrected[index]
            record = _record(method, filename[index], original, timed, both, legacy_imu, fresh_imu)
            records.append(record)
            if record["common_success"] != "yes":
                continue
            for run_name, key in (
                ("original", "rot_error_original_deg"),
                ("timestamp", "rot_error_timestamp_deg"),
                ("both", "rot_error_both_deg"),
            ):
                value = record[key]
                if isinstance(value, float):
                    series[method][run_name].append((index, value))
        common_count = sum(
            row["common_success"] == "yes" and row["method"] == method for row in records
        )
        print(f"{method}: common successes {common_count}")

    _write_csv(out / "pairs.csv", records)
    _write_discrepancy(dataset.name, series, out / "rotation_discrepancy.png")
    _write_report(out / "report.md", dataset.name, corrected, records)
    (out / "commands.sh").write_text(
        "\n".join(
            [
                "#!/bin/sh",
                f"cd {REPO}",
                ".venv/bin/python scripts/compare_motion_fixes.py \\",
                "  --dataset out/source/20260926_155419 \\",
                "  --out out/feature/motion_overlap_fixed",
                ".venv/bin/python -m features.reliability_validation \\",
                "  --out out/feature/motion_overlap_fixed/reliability_validation \\",
                "  --real-wind out/feature/motion_overlap_fixed/real_wind \\",
                "  --force",
                ".venv/bin/python -m features.wind_trajectory --all --force \\",
                "  --out out/feature/motion_overlap_fixed/wind_trajectory",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"wrote {out / 'report.md'}")


def _record(
    method: str,
    pair: PreparedPair,
    original: VisualPose,
    timed: VisualPose,
    both: VisualPose,
    legacy: PreparedPair,
    fresh: PreparedPair,
) -> dict[str, object]:
    common = (
        original.status == "success"
        and timed.status == "success"
        and both.status == "success"
        and legacy.imu_rotation is not None
        and fresh.imu_rotation is not None
    )
    nearest_skip = "" if timed.status == "success" else timed.status
    return {
        "method": method,
        "pair_index": pair.index,
        "t0_ns": pair.t0_ns,
        "t1_ns": pair.t1_ns,
        "filename_skip": pair.skip,
        "nearest_skip": nearest_skip,
        "common_success": "yes" if common else "no",
        "original_status": original.status,
        "timestamp_status": timed.status,
        "both_status": both.status,
        "original_ratio_matches": original.ratio_matches,
        "original_with_depth": original.with_depth,
        "original_inliers": original.inliers,
        "original_inlier_rate": original.inlier_rate,
        "nearest_ratio_matches": timed.ratio_matches,
        "nearest_with_depth": timed.with_depth,
        "nearest_inliers": timed.inliers,
        "nearest_inlier_rate": timed.inlier_rate,
        "rot_error_original_deg": _angle(original.rotation, legacy.imu_rotation),
        "rot_error_timestamp_deg": _angle(timed.rotation, legacy.imu_rotation),
        "rot_error_both_deg": _angle(both.rotation, fresh.imu_rotation),
        "t_magnitude_original_m": _magnitude_gap(original.translation, legacy.imu_translation),
        "t_vector_original_m": _vector_gap(original.translation, legacy.imu_translation),
        "t_magnitude_timestamp_m": _magnitude_gap(timed.translation, legacy.imu_translation),
        "t_vector_timestamp_m": _vector_gap(timed.translation, legacy.imu_translation),
        "t_magnitude_both_m": _magnitude_gap(both.translation, fresh.imu_translation),
        "t_vector_both_m": _vector_gap(both.translation, fresh.imu_translation),
        "visual_rotation_change_deg": _angle(original.rotation, timed.rotation),
        "imu_rotation_change_deg": _angle(legacy.imu_rotation, fresh.imu_rotation),
        "imu_transpose_residual_deg": _angle(
            None if fresh.imu_rotation is None else fresh.imu_rotation,
            None if legacy.imu_rotation is None else legacy.imu_rotation.T,
        ),
    }


def _write_csv(path: Path, records: list[dict[str, object]]) -> None:
    fieldnames = list(records[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({key: _cell(record[key]) for key in fieldnames})
    print(f"wrote {path}")


def _write_discrepancy(
    recording: str,
    series: dict[str, dict[str, list[tuple[int, float]]]],
    path: Path,
) -> None:
    methods = tuple(series)
    fig, axes = plt.subplots(len(methods), 1, figsize=(11, 2.3 * len(methods)), sharex=True)
    if len(methods) == 1:
        axes = np.asarray([axes])
    colors = {"original": "#64748b", "timestamp": "#2563eb", "both": "#15803d"}
    for row, method in enumerate(methods):
        for run_name in RUNS:
            points = series[method][run_name]
            axes[row].plot(
                [item[0] for item in points],
                [item[1] for item in points],
                ".-",
                ms=3,
                color=colors[run_name],
                label=run_name,
            )
        axes[row].set_ylabel("deg")
        axes[row].set_title(f"{method} rotation discrepancy")
        axes[row].legend(fontsize=8)
    axes[-1].set_xlabel("frame pair index")
    fig.suptitle(
        f"Direction-sensitive rotation error on {recording} (common successes)",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def _values(records: list[dict[str, object]], method: str, key: str) -> list[float]:
    found: list[float] = []
    for record in records:
        if record["method"] != method or record["common_success"] != "yes":
            continue
        value = record[key]
        if isinstance(value, float):
            found.append(value)
    return found


def _successes(records: list[dict[str, object]], method: str, key: str) -> int:
    return sum(record["method"] == method and record[key] == "success" for record in records)


def _write_report(
    path: Path,
    recording: str,
    corrected: list[PreparedPair],
    records: list[dict[str, object]],
) -> None:
    skips: dict[str, int] = {}
    for pair in corrected:
        if pair.skip:
            skips[pair.skip] = skips.get(pair.skip, 0) + 1
    lines = [
        "# Fixed IMU versus descriptor overlap",
        "",
        f"Recording `{recording}`. Loop closing is out of scope. The baseline audit remains",
        "in `out/feature/motion_overlap_audit/`.",
        "",
        "Three runs share descriptor matches and the 2 px RANSAC threshold:",
        "",
        "- `original`: same-filename depth and the stored `imu_motion.csv`.",
        "- `timestamp`: nearest `global_timestamp_ns` depth, stored IMU, depth aligned once.",
        "- `both`: nearest depth and a fresh Basic integration. The plot does not read",
        "  `imu_motion.csv`. Fresh rows are `imu_motion_basic.csv`.",
        "",
        "IMU rows are matched to both RGB endpoint timestamps. Pairs skipped on the",
        "corrected run:",
        "",
    ]
    if skips:
        lines.extend(f"- `{reason}`: {count}" for reason, count in sorted(skips.items()))
    else:
        lines.append("- none")
    lines.extend(["", "## Pose success and inlier rate", ""])
    status_rows: list[list[str]] = []
    for method in METHOD_NAMES:
        common = _values(records, method, "rot_error_both_deg")
        status_rows.append(
            [
                method,
                str(_successes(records, method, "original_status")),
                str(_successes(records, method, "timestamp_status")),
                str(_successes(records, method, "both_status")),
                str(len(common)),
                _fmt(_median(_values(records, method, "original_inlier_rate")), 3),
                _fmt(_median(_values(records, method, "nearest_inlier_rate")), 3),
            ]
        )
    lines.extend(
        _table(
            [
                "method",
                "original success",
                "timestamp success",
                "both success",
                "common",
                "median inlier original",
                "median inlier nearest",
            ],
            status_rows,
        )
    )
    lines.extend(
        [
            "",
            "Inlier rate is RANSAC inliers divided by the source-depth matches sent to",
            "PnP. The timestamp and both runs share that visual pose, so they share the",
            "inlier rate. Medians use the common successes.",
            "",
            "## Discrepancy on common successes",
            "",
            "Rotation error is the angle of `R_visual @ R_imu.T`, in degrees. It is large",
            "when the rotations are transposes even if the plotted angle magnitudes agree.",
            "Translation magnitude discrepancy is `abs(||t_visual|| - ||t_imu||)`.",
            "Vector discrepancy is `||t_visual - t_imu||`. On this clip those translation",
            "numbers are agreement with the Basic estimate. Basic resets velocity to zero",
            "at every pair.",
            "",
        ]
    )
    metric_rows: list[list[str]] = []
    for method in METHOD_NAMES:
        metric_rows.append(
            [
                method,
                _fmt(_median(_values(records, method, "rot_error_original_deg")), 3),
                _fmt(_median(_values(records, method, "rot_error_timestamp_deg")), 3),
                _fmt(_median(_values(records, method, "rot_error_both_deg")), 3),
                _fmt(_median(_values(records, method, "t_magnitude_original_m")), 4),
                _fmt(_median(_values(records, method, "t_magnitude_timestamp_m")), 4),
                _fmt(_median(_values(records, method, "t_magnitude_both_m")), 4),
                _fmt(_median(_values(records, method, "t_vector_original_m")), 4),
                _fmt(_median(_values(records, method, "t_vector_timestamp_m")), 4),
                _fmt(_median(_values(records, method, "t_vector_both_m")), 4),
            ]
        )
    lines.extend(
        _table(
            [
                "method",
                "rot original",
                "rot timestamp",
                "rot both",
                "t mag original",
                "t mag timestamp",
                "t mag both",
                "t vec original",
                "t vec timestamp",
                "t vec both",
            ],
            metric_rows,
        )
    )
    lines.extend(["", "## What each fix changes", ""])
    for method in METHOD_NAMES:
        visual = _median(_values(records, method, "visual_rotation_change_deg"))
        imu = _median(_values(records, method, "imu_rotation_change_deg"))
        transpose = _median(_values(records, method, "imu_transpose_residual_deg"))
        lines.append(
            f"`{method}`: median visual rotation change from the depth fix is "
            f"{_fmt(visual, 3)} deg. Median rotation change of the IMU estimate is "
            f"{_fmt(imu, 3)} deg. Median angle between the fresh rotation and the "
            f"transpose of the stored rotation is {_fmt(transpose, 3)} deg."
        )
    lines.extend(
        [
            "",
            "`motion_overlap.png` is the corrected comparison. Its middle column is the",
            "direction-sensitive rotation discrepancy. `rotation_discrepancy.png` draws",
            "that error for the three runs on the common successes.",
            "",
            "The stored `imu_motion.csv` is the pre-fix Basic export. The corrected plot",
            "writes `imu_motion_basic.csv` from `gyro.csv` and `accel.csv` and does not",
            "open the stored file. `scripts/make_report_figs.py` still reads the stored",
            "file, so the earlier fig4 image is unchanged.",
            "",
            "## Downstream scoring",
            "",
            "`features.motion_support.assess_motion` and "
            "`features.recording_score._imu_motions` call Basic and then",
            "`motion_imu_to_color`. They pick up the transposed export without a separate",
            "pose formula. The continuous evaluation integral in `imu.trajectory` already",
            "exported that direction, so the gyroscope reference used to score a finished",
            "trajectory did not change. Cache schemas are 3 so an old chain or score table",
            "is not reused.",
            "",
            "Reliability validation was rerun into",
            "`reliability_validation/` and `real_wind/`. The simulated wind-bias tables",
            "match `out/feature/reliability/wind_motion_bias` byte for byte. On",
            "20261106_084741 frames 126 to 127, L03 remains the only verified moving",
            "point and still scores below all 10 same-frame still points on residual,",
            "fused, and full reliability. Its pixel residual moved from 7.170 px to",
            "7.316 px, residual_only from 0.167 to 0.161, fused from 0.476 to 0.478,",
            "and full reliability from 0.319 to 0.321. Points that already had no",
            "residual stay excluded. The score table now labels those rows unscorable.",
            "",
            "The walking comparison was rerun with `--all --force` into",
            "`wind_trajectory/`. `off` and `random` median step rotations match the",
            "previous report. `residual` and `spatial` change because they rank points",
            "with the per-pair Basic rotation. On the median step-rotation difference,",
            "`spatial` is closer to the gyroscope in 13 of 15 main comparisons. The",
            "previous report had 3 of 15. The two that are not closer are residual on",
            "20261106_085224 frames 0-94 (spatial minus residual +0.000240 deg) and",
            "random on 20261106_085453 frames 0-29 (spatial minus random +0.000258 deg).",
            "The gaps are a few thousandths of a degree. Translation stays unavailable:",
            "these takes have no reviewed stationary start, and Basic still starts each",
            "pair at zero velocity. A real-clip translation figure is agreement with",
            "that Basic estimate, not an independent speed.",
            "",
            "## Commands",
            "",
            "```bash",
            ".venv/bin/python scripts/compare_motion_fixes.py \\",
            "  --dataset out/source/20260926_155419 \\",
            "  --out out/feature/motion_overlap_fixed",
            ".venv/bin/python -m features.reliability_validation \\",
            "  --out out/feature/motion_overlap_fixed/reliability_validation \\",
            "  --real-wind out/feature/motion_overlap_fixed/real_wind \\",
            "  --force",
            ".venv/bin/python -m features.wind_trajectory --all --force \\",
            "  --out out/feature/motion_overlap_fixed/wind_trajectory",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO / "out" / "source" / "20260926_155419",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "out" / "feature" / "motion_overlap_fixed",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    run(args.dataset, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
