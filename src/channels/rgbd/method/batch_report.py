"""Tables, charts, and a report for simulator feature matching."""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

from channels.rgbd.method.consistency import median_or_none
from channels.rgbd.method.registry import METHOD_COLORS, METHOD_NAMES
from channels.rgbd.method.score import MatchAuditRow, csv_float

if TYPE_CHECKING:
    from channels.rgbd.method.evaluate import SimulatorRow

_METHODS = METHOD_NAMES
_COLORS = METHOD_COLORS
_RATIO_THRESHOLDS = tuple(index / 20.0 for index in range(10, 21))


def write_simulator_report(
    output_dir: Path,
    manifest_path: Path,
    rows: list[SimulatorRow],
    match_rows: list[MatchAuditRow],
    tolerance_px: float,
) -> Path:
    """Write pooled tables, viewpoint charts, and a report next to the CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.csv"
    pr_path = output_dir / "ratio_precision_recall.csv"
    run_path = output_dir / "run.json"
    analysis_path = output_dir / "analysis.md"
    _write_summary(summary_path, rows, match_rows)
    if match_rows:
        _write_ratio_pr(pr_path, match_rows)
    run_config = _run_config(manifest_path, output_dir, tolerance_px, rows)
    run_path.write_text(json.dumps(run_config, indent=2) + "\n")
    _write_xy_chart(
        output_dir / "precision_vs_rotation.svg",
        rows,
        "rotation_deg",
        "precision",
        "Correct-match fraction versus relative rotation",
        "Relative rotation (deg)",
        "Precision",
        0.0,
        1.0,
    )
    _write_xy_chart(
        output_dir / "selected_precision_vs_rotation.svg",
        rows,
        "rotation_deg",
        "selected_precision",
        "Selected-match precision versus relative rotation",
        "Relative rotation (deg)",
        "Selected precision",
        0.0,
        1.0,
    )
    _write_xy_chart(
        output_dir / "retention_vs_rotation.svg",
        rows,
        "rotation_deg",
        "retention",
        "Feature retention versus relative rotation",
        "Relative rotation (deg)",
        "Retention",
        0.0,
        1.0,
    )
    error_max = max((row.median_error_px for row in rows), default=1.0)
    _write_xy_chart(
        output_dir / "median_error_vs_rotation.svg",
        rows,
        "rotation_deg",
        "median_error_px",
        "Median match error versus relative rotation",
        "Relative rotation (deg)",
        "Median error (px)",
        0.0,
        max(1.0, error_max * 1.1),
    )
    _write_xy_chart(
        output_dir / "precision_vs_translation.svg",
        rows,
        "translation_norm_m",
        "precision",
        "Correct-match fraction versus camera translation",
        "Translation (m)",
        "Precision",
        0.0,
        1.0,
    )
    _write_xy_chart(
        output_dir / "precision_vs_image_shift.svg",
        rows,
        "image_shift_px",
        "precision",
        "Correct-match fraction versus image-center shift",
        "Image-center shift (px)",
        "Precision",
        0.0,
        1.0,
    )
    if any(row.source_frame is not None for row in rows):
        _write_xy_chart(
            output_dir / "precision_vs_source_frame.svg",
            rows,
            "source_frame",
            "precision",
            "Correct-match fraction versus source frame",
            "Source frame in the recording",
            "Precision",
            0.0,
            1.0,
        )
        _write_xy_chart(
            output_dir / "ransac_error_vs_source_frame.svg",
            rows,
            "source_frame",
            "ransac_error_px",
            "RANSAC homography error versus source frame",
            "Source frame in the recording",
            "Transfer error (px)",
            0.0,
            max(
                (row.ransac_error_px for row in rows if row.ransac_error_px is not None),
                default=1.0,
            )
            * 1.1
            or 1.0,
        )
        vo_max = max(
            (row.vo_rotation_error_deg for row in rows if row.vo_rotation_error_deg is not None),
            default=1.0,
        )
        _write_xy_chart(
            output_dir / "vo_rotation_error_vs_source_frame.svg",
            rows,
            "source_frame",
            "vo_rotation_error_deg",
            "Two-frame VO rotation error versus source frame",
            "Source frame in the recording",
            "Rotation error (deg)",
            0.0,
            max(1.0, min(vo_max, 10.0) * 1.1),
        )
    if match_rows:
        _write_pr_chart(output_dir / "ratio_precision_recall.svg", match_rows)
        _write_ratio_bars(output_dir / "descriptor_ratio_correct_wrong.svg", match_rows)
    analysis_path.write_text(
        _analysis_markdown(run_config, rows, match_rows, tolerance_px, output_dir)
    )
    return analysis_path


def _run_config(
    manifest_path: Path,
    output_dir: Path,
    tolerance_px: float,
    rows: list[SimulatorRow],
) -> dict[str, object]:
    simulate_path = manifest_path.parent / "simulate_args.json"
    simulate: object = None
    if simulate_path.is_file():
        simulate = json.loads(simulate_path.read_text())
    evaluate_command = f"python3 -m channels.rgbd.method.evaluate {manifest_path.parent}"
    return {
        "evaluate": {
            "command": evaluate_command,
            "manifest": str(manifest_path),
            "output_dir": str(output_dir),
            "tolerance_px": tolerance_px,
            "methods": list(_METHODS),
            "selection": {
                "ratio_threshold": 0.8,
                "reprojection_threshold_px": 3.0,
            },
            "correct_match": (
                f"pixel error <= {tolerance_px:g} px versus the simulator homography"
            ),
            "pairs": len({row.pair_id for row in rows}),
        },
        "simulate": simulate,
    }


def _write_summary(
    path: Path,
    rows: list[SimulatorRow],
    match_rows: list[MatchAuditRow],
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "method",
                "pairs",
                "mean_precision",
                "pooled_precision",
                "mean_selected_precision",
                "pooled_selected_precision",
                "mean_retention",
                "mean_selected",
                "mean_selected_correct",
                "mean_median_error_px",
                "mean_ransac_error_px",
                "vo_success_rate",
                "median_vo_rotation_error_deg",
                "median_vo_direction_error_deg",
                "median_vo_translation_error_m",
                "median_ratio_correct",
                "median_ratio_wrong",
                "median_margin_correct",
                "median_margin_wrong",
                "mean_runtime_ms",
            ]
        )
        for method in _METHODS:
            group = [row for row in rows if row.method == method]
            audits = [row for row in match_rows if row.method == method]
            if not group:
                continue
            writer.writerow(
                [
                    method,
                    len(group),
                    csv_float(_mean([row.precision for row in group])),
                    csv_float(
                        _pooled(
                            [row.correct for row in group],
                            [row.matches for row in group],
                        )
                    ),
                    csv_float(_mean([row.selected_precision for row in group])),
                    csv_float(
                        _pooled(
                            [row.selected_correct for row in group],
                            [row.selected for row in group],
                        )
                    ),
                    csv_float(_mean([row.retention for row in group])),
                    csv_float(_mean([float(row.selected) for row in group])),
                    csv_float(_mean([float(row.selected_correct) for row in group])),
                    csv_float(_mean([row.median_error_px for row in group])),
                    csv_float(
                        _mean(
                            [
                                row.ransac_error_px
                                for row in group
                                if row.ransac_error_px is not None
                            ]
                        )
                    ),
                    csv_float(_vo_success(group)),
                    csv_float(median_or_none(_vo_values(group, "rotation"))),
                    csv_float(median_or_none(_vo_values(group, "direction"))),
                    csv_float(median_or_none(_vo_values(group, "translation"))),
                    csv_float(median_or_none(_ratios(audits, correct=True))),
                    csv_float(median_or_none(_ratios(audits, correct=False))),
                    csv_float(median_or_none(_margins(audits, correct=True))),
                    csv_float(median_or_none(_margins(audits, correct=False))),
                    csv_float(_mean([row.runtime_ms for row in group])),
                ]
            )


def _write_ratio_pr(path: Path, match_rows: list[MatchAuditRow]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "ratio_threshold", "kept", "correct", "precision", "recall"])
        for method in _METHODS:
            audits = [row for row in match_rows if row.method == method and row.ratio is not None]
            n_correct = sum(1 for row in audits if row.correct)
            for threshold in _RATIO_THRESHOLDS:
                kept = [row for row in audits if row.ratio is not None and row.ratio <= threshold]
                correct = sum(1 for row in kept if row.correct)
                writer.writerow(
                    [
                        method,
                        f"{threshold:.2f}",
                        len(kept),
                        correct,
                        csv_float(correct / len(kept) if kept else 0.0),
                        csv_float(correct / n_correct if n_correct else 0.0),
                    ]
                )


def _write_xy_chart(
    path: Path,
    rows: list[SimulatorRow],
    x_field: str,
    y_field: str,
    title: str,
    x_label: str,
    y_label: str,
    y_min: float,
    y_max: float,
) -> None:
    series: dict[str, list[tuple[float, float]]] = {}
    for method in _METHODS:
        points: list[tuple[float, float]] = []
        for row in rows:
            if row.method != method:
                continue
            x_value = getattr(row, x_field)
            y_value = getattr(row, y_field)
            if not isinstance(x_value, (int, float)) or not isinstance(y_value, (int, float)):
                continue
            if isinstance(x_value, bool) or isinstance(y_value, bool):
                continue
            points.append((float(x_value), float(y_value)))
        points.sort(key=lambda item: item[0])
        if points:
            series[method] = points
    xs = [x for points in series.values() for x, _ in points]
    if not xs:
        return
    x_min = min(xs)
    x_max = max(xs)
    if x_max <= x_min:
        x_max = x_min + 1.0
    _write_svg(path, title, x_label, y_label, series, x_min, x_max, y_min, y_max)


def _write_pr_chart(path: Path, match_rows: list[MatchAuditRow]) -> None:
    series: dict[str, list[tuple[float, float]]] = {}
    for method in _METHODS:
        audits = [row for row in match_rows if row.method == method and row.ratio is not None]
        n_correct = sum(1 for row in audits if row.correct)
        points: list[tuple[float, float]] = []
        for threshold in _RATIO_THRESHOLDS:
            kept = [row for row in audits if row.ratio is not None and row.ratio <= threshold]
            correct = sum(1 for row in kept if row.correct)
            precision = correct / len(kept) if kept else 0.0
            recall = correct / n_correct if n_correct else 0.0
            points.append((recall, precision))
        if points:
            series[method] = points
    _write_svg(
        path,
        "Precision-recall while sweeping the Lowe ratio",
        "Recall of ground-truth-correct matches",
        "Precision",
        series,
        0.0,
        1.0,
        0.0,
        1.0,
    )


def _write_ratio_bars(path: Path, match_rows: list[MatchAuditRow]) -> None:
    width, height = 960, 520
    left, top, right, bottom = 76, 64, 28, 90
    plot_width = width - left - right
    plot_height = height - top - bottom
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="32" font-family="sans-serif" font-size="20" '
        'font-weight="bold">Median Lowe ratio of correct versus wrong matches</text>',
    ]
    for tick in range(6):
        value = tick / 5.0
        y = top + plot_height * (1.0 - value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" '
            'stroke="#e5e7eb"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 5:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="13">{value:.1f}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#111827"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_height}" '
        f'x2="{left + plot_width}" y2="{top + plot_height}" stroke="#111827"/>'
    )
    group_width = plot_width / len(_METHODS)
    bar_width = group_width * 0.28
    for index, method in enumerate(_METHODS):
        audits = [row for row in match_rows if row.method == method]
        correct = median_or_none(_ratios(audits, correct=True)) or 0.0
        wrong = median_or_none(_ratios(audits, correct=False)) or 0.0
        center = left + group_width * (index + 0.5)
        x_correct = center - bar_width - 4
        x_wrong = center + 4
        y_correct = top + plot_height * (1.0 - correct)
        y_wrong = top + plot_height * (1.0 - wrong)
        parts.append(
            f'<rect x="{x_correct:.1f}" y="{y_correct:.1f}" width="{bar_width:.1f}" '
            f'height="{plot_height * correct:.1f}" fill="{_COLORS[method]}"/>'
        )
        parts.append(
            f'<rect x="{x_wrong:.1f}" y="{y_wrong:.1f}" width="{bar_width:.1f}" '
            f'height="{plot_height * wrong:.1f}" fill="{_COLORS[method]}" '
            f'fill-opacity="0.35" stroke="{_COLORS[method]}" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{center:.1f}" y="{top + plot_height + 28}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="14">{method.upper()}</text>'
        )
    parts.append(f'<rect x="{left}" y="{height - 36}" width="14" height="14" fill="#111827"/>')
    parts.append(
        f'<text x="{left + 22}" y="{height - 24}" font-family="sans-serif" '
        'font-size="13">correct</text>'
    )
    parts.append(
        f'<rect x="{left + 110}" y="{height - 36}" width="14" height="14" '
        'fill="#111827" fill-opacity="0.35" stroke="#111827"/>'
    )
    parts.append(
        f'<text x="{left + 132}" y="{height - 24}" font-family="sans-serif" '
        'font-size="13">wrong</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def _write_svg(
    path: Path,
    title: str,
    x_label: str,
    y_label: str,
    series: dict[str, list[tuple[float, float]]],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> None:
    width, height = 960, 520
    left, top, right, bottom = 76, 64, 28, 90
    plot_width = width - left - right
    plot_height = height - top - bottom
    x_span = x_max - x_min
    y_span = y_max - y_min if y_max > y_min else 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="32" font-family="sans-serif" font-size="20" '
        f'font-weight="bold">{html.escape(title)}</text>',
    ]
    for tick in range(6):
        value = y_min + y_span * tick / 5.0
        y = top + plot_height * (1.0 - tick / 5.0)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" '
            'stroke="#e5e7eb"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 5:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="13">{_tick(value)}</text>'
        )
    for tick in range(6):
        value = x_min + x_span * tick / 5.0
        x = left + plot_width * tick / 5.0
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_height + 28}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="13">{_tick(value)}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#111827"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_height}" '
        f'x2="{left + plot_width}" y2="{top + plot_height}" stroke="#111827"/>'
    )
    parts.append(
        f'<text x="{left + plot_width / 2:.1f}" y="{height - 18}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="13">{html.escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="18" y="{top + plot_height / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 18 {top + plot_height / 2:.1f})" '
        f'font-family="sans-serif" font-size="13">{html.escape(y_label)}</text>'
    )
    for method, points in series.items():
        mapped: list[str] = []
        for x_value, y_value in points:
            x = left + plot_width * (x_value - x_min) / x_span
            y = top + plot_height * (1.0 - (y_value - y_min) / y_span)
            mapped.append(f"{x:.1f},{y:.1f}")
        color = _COLORS[method]
        parts.append(
            f'<polyline points="{" ".join(mapped)}" fill="none" stroke="{color}" stroke-width="3"/>'
        )
        for point in mapped:
            x_text, y_text = point.split(",")
            parts.append(f'<circle cx="{x_text}" cy="{y_text}" r="4" fill="{color}"/>')
    legend_x = left + 8
    legend_y = height - 48
    for index, method in enumerate(_METHODS):
        if method not in series:
            continue
        x = legend_x + index * 132
        parts.append(
            f'<line x1="{x}" y1="{legend_y}" x2="{x + 24}" y2="{legend_y}" '
            f'stroke="{_COLORS[method]}" stroke-width="4"/>'
        )
        parts.append(
            f'<text x="{x + 31}" y="{legend_y + 5}" font-family="sans-serif" '
            f'font-size="14">{method.upper()}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def _analysis_markdown(
    run_config: dict[str, object],
    rows: list[SimulatorRow],
    match_rows: list[MatchAuditRow],
    tolerance_px: float,
    output_dir: Path,
) -> str:
    evaluate = _mapping(run_config.get("evaluate"))
    simulate = run_config.get("simulate")
    command_lines = ["## Commands", ""]
    if isinstance(simulate, dict):
        simulate_map = _mapping(simulate)
        command = simulate_map.get("command")
        parsed = simulate_map.get("parsed")
        if isinstance(command, str):
            command_lines.extend(
                ["Generate the planar viewpoints:", "", "```bash", command, "```", ""]
            )
        if isinstance(parsed, dict):
            parsed_map = _mapping(parsed)
            command_lines.extend(
                [
                    "Parsed generate parameters:",
                    "",
                    f"- source dataset: `{parsed_map.get('dataset')}`",
                    f"- source frame: `{parsed_map.get('frame')}`",
                    f"- camera height: `{parsed_map.get('height')}` m",
                    f"- samples: `{parsed_map.get('samples')}`",
                    f"- motion xyz mean (m): `{parsed_map.get('motion_xyz')}`",
                    f"- motion rpy mean (deg): `{parsed_map.get('motion_rpy')}`",
                    f"- sigma xyz (m): `{parsed_map.get('sigma_xyz')}`",
                    f"- sigma rpy (deg): `{parsed_map.get('sigma_rpy')}`",
                    f"- seed: `{parsed_map.get('seed')}`",
                    "",
                ]
            )
    else:
        command_lines.extend(
            [
                "This folder has no `simulate_args.json`. Report the generate command from the",
                "simulator run that produced `simulation_ground_truth.json`.",
                "",
            ]
        )
    evaluate_command = evaluate.get("command")
    command_lines.extend(
        [
            "Score ORB, SIFT, HOG, and BFM against the stored homography:",
            "",
            "```bash",
            str(evaluate_command),
            "```",
            "",
        ]
    )
    pair_rows = _unique_pairs(rows)
    pair_lines = [
        "## Viewpoint range",
        "",
        "Ground truth is the plane-induced homography written by the simulator, not a",
        "descriptor-defined match. Rotation is the angle of `r10`. Translation is `||t10||`.",
        "Image-center shift is that homography applied to the image center.",
        "",
        f"Paired source-sim views: {len(pair_rows)}.",
        "",
    ]
    unique_motions = {
        (
            None if row.translation_norm_m is None else round(row.translation_norm_m, 4),
            None if row.rotation_deg is None else round(row.rotation_deg, 3),
            None if row.roll_deg is None else round(row.roll_deg, 2),
            None if row.pitch_deg is None else round(row.pitch_deg, 2),
            None if row.yaw_deg is None else round(row.yaw_deg, 2),
        )
        for row in pair_rows
    }
    if len(unique_motions) == 1:
        row = pair_rows[0]
        rpy = "—"
        if row.roll_deg is not None and row.pitch_deg is not None and row.yaw_deg is not None:
            rpy = f"{row.roll_deg:.2f}, {row.pitch_deg:.2f}, {row.yaw_deg:.2f}"
        pair_lines.extend(
            [
                "Every pair uses the same commanded transport:",
                "",
                f"- translation `||t10||`: {_md_float(row.translation_norm_m)} m",
                f"- relative rotation: {_md_float(row.rotation_deg)} deg",
                f"- commanded rpy (deg): {rpy}",
                f"- image-center shift: {row.image_shift_px:.1f} px",
                "",
                "This batch can rank detectors and source frames under that transport. It cannot",
                "rank roll versus pitch versus yaw against each other.",
                "",
            ]
        )
    else:
        pair_lines.extend(
            [
                "| pair | translation (m) | rotation (deg) | commanded rpy (deg) "
                "| center shift (px) |",
                "| --- | ---: | ---: | --- | ---: |",
            ]
        )
        for row in pair_rows[:24]:
            rpy = ""
            if row.roll_deg is not None and row.pitch_deg is not None and row.yaw_deg is not None:
                rpy = f"{row.roll_deg:.2f}, {row.pitch_deg:.2f}, {row.yaw_deg:.2f}"
            pair_lines.append(
                f"| `{row.pair_id}` | {_md_float(row.translation_norm_m)} | "
                f"{_md_float(row.rotation_deg)} | {rpy} | {row.image_shift_px:.1f} |"
            )
        if len(pair_rows) > 24:
            pair_lines.append(f"| … | {len(pair_rows) - 24} more pairs | | | |")
        pair_lines.append("")
    method_lines = [
        "## Method comparison",
        "",
        f"A match is correct when its pixel error is at most {tolerance_px:g} px.",
        "Selection is Lowe ratio 0.8, then RANSAC homography at the same 3 px threshold.",
        "Pooled precision weights every match equally; mean precision averages the pairs.",
        "",
        "| method | pooled precision | selected pooled | mean retention "
        "| mean selected correct | mean RANSAC error (px) | mean runtime (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in _METHODS:
        group = [row for row in rows if row.method == method]
        if not group:
            continue
        ransac = [row.ransac_error_px for row in group if row.ransac_error_px is not None]
        method_lines.append(
            "| {method} | {precision:.3f} | {selected:.3f} | {retention:.3f} "
            "| {kept:.1f} | {ransac} | {runtime:.1f} |".format(
                method=method.upper(),
                precision=_pooled([row.correct for row in group], [row.matches for row in group]),
                selected=_pooled(
                    [row.selected_correct for row in group],
                    [row.selected for row in group],
                ),
                retention=_mean([row.retention for row in group]),
                kept=_mean([float(row.selected_correct) for row in group]),
                ransac=_md_float(_mean(ransac) if ransac else None),
                runtime=_mean([row.runtime_ms for row in group]),
            )
        )
    method_lines.extend(
        [
            "",
            "### Two-frame visual odometry",
            "",
            "Lowe-ratio matches back-project through the source depth image, then EPnP-RANSAC",
            "(2 px) and an iterative refine solve the camera motion.",
            "Errors compare with the simulator `r10`, `t10`.",
            "Success means PnP returned a pose. Medians cover successful pairs only.",
            "",
            "| method | success | median inliers | rotation error (deg) "
            "| direction error (deg) | translation error (m) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for method in _METHODS:
        group = [row for row in rows if row.method == method]
        if not group:
            continue
        inliers = [float(row.vo_inliers) for row in group if row.vo_inliers > 0]
        method_lines.append(
            "| {method} | {success:.3f} | {inliers} | {rot} | {direction} | {trans} |".format(
                method=method.upper(),
                success=_vo_success(group),
                inliers=_md_float(median_or_none(inliers)),
                rot=_md_float(median_or_none(_vo_values(group, "rotation"))),
                direction=_md_float(median_or_none(_vo_values(group, "direction"))),
                trans=_md_float(median_or_none(_vo_values(group, "translation"))),
            )
        )
    method_lines.append("")
    pair_method_lines = [
        "## Hardest source frames",
        "",
        "Ten pairs with the lowest mean precision across the four methods.",
        "",
        "| pair | source | ORB | SIFT | HOG | BFM | ORB RANSAC px | SIFT RANSAC px |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_pair: dict[str, dict[str, SimulatorRow]] = {}
    for row in rows:
        by_pair.setdefault(row.pair_id, {})[row.method] = row

    def _pair_mean_precision(pair_id: str) -> float:
        group = by_pair[pair_id]
        return _mean([item.precision for item in group.values()])

    hardest = sorted(pair_rows, key=lambda row: _pair_mean_precision(row.pair_id))[:10]
    for sample in hardest:
        group = by_pair[sample.pair_id]
        pair_method_lines.append(
            "| `{pair}` | {source} | {orb:.3f} | {sift:.3f} | {hog:.3f} | {bfm:.3f} | "
            "{orb_h} | {sift_h} |".format(
                pair=sample.pair_id,
                source="—" if sample.source_frame is None else sample.source_frame,
                orb=group["orb"].precision,
                sift=group["sift"].precision,
                hog=group["hog"].precision,
                bfm=group["bfm"].precision,
                orb_h=_md_float(group["orb"].ransac_error_px),
                sift_h=_md_float(group["sift"].ransac_error_px),
            )
        )
    pair_method_lines.append("")
    observation_lines = ["## Observations", ""]
    observation_lines.extend(_observations(rows, match_rows))
    observation_lines.append("")
    figure_lines = [
        "## Figures",
        "",
        "Charts sit next to this report:",
        "",
        f"- `{output_dir / 'precision_vs_rotation.svg'}`",
        f"- `{output_dir / 'selected_precision_vs_rotation.svg'}`",
        f"- `{output_dir / 'retention_vs_rotation.svg'}`",
        f"- `{output_dir / 'median_error_vs_rotation.svg'}`",
        f"- `{output_dir / 'precision_vs_translation.svg'}`",
        f"- `{output_dir / 'precision_vs_image_shift.svg'}`",
        f"- `{output_dir / 'precision_vs_source_frame.svg'}`",
        f"- `{output_dir / 'ransac_error_vs_source_frame.svg'}`",
        f"- `{output_dir / 'vo_rotation_error_vs_source_frame.svg'}`",
        f"- `{output_dir / 'ratio_precision_recall.svg'}`",
        f"- `{output_dir / 'descriptor_ratio_correct_wrong.svg'}`",
        "",
        "## Limits",
        "",
        "- The lawn is a static plane. These pairs do not measure non-rigid grass motion.",
        "- If every pair shares one commanded rpy/xyz, this run cannot say which axis is harder.",
        "- Two-frame VO uses the source `depth/` image only. Valid masks, geometry depth, and",
        "  IMU are in the simulator folder but unused here.",
        "- Selection uses one Lowe threshold for every descriptor.",
        "- RANSAC error and PnP error are two-view motion, not a VIO trajectory.",
        "",
    ]
    protocol_lines = [
        "# Simulator matching report",
        "",
        "Four descriptors see the same planar 6-DoF pairs. Pixel answers come from the",
        "simulator homography. Descriptor distance never defines ground truth.",
        "",
        f"Output directory: `{output_dir}`",
        "",
    ]
    return "\n".join(
        protocol_lines
        + command_lines
        + pair_lines
        + method_lines
        + pair_method_lines
        + observation_lines
        + figure_lines
    )


def _observations(rows: list[SimulatorRow], match_rows: list[MatchAuditRow]) -> list[str]:
    lines: list[str] = []
    worst: SimulatorRow | None = None
    for row in rows:
        if worst is None or row.precision < worst.precision:
            worst = row
    if worst is not None:
        lines.append(
            f"- Hardest cell in this batch: `{worst.pair_id}` / {worst.method.upper()} "
            f"at {worst.precision:.3f} precision, median error {worst.median_error_px:.1f} px, "
            f"rotation {_md_float(worst.rotation_deg)} deg."
        )
        same = [row for row in rows if row.pair_id == worst.pair_id]
        others = ", ".join(
            f"{row.method.upper()} {row.precision:.3f}"
            for row in same
            if row.method != worst.method
        )
        if others:
            lines.append(f"- Same pair, other methods: {others}.")
    selected = [row.selected_precision for row in rows]
    if selected and min(selected) >= 0.95:
        lines.append(
            "- After ratio and RANSAC, selected precision stays at or above 0.95 for every "
            "method and pair. Selection trades quantity for correctness."
        )
    ransac_means: list[str] = []
    for method in _METHODS:
        group = [row for row in rows if row.method == method]
        errors = [row.ransac_error_px for row in group if row.ransac_error_px is not None]
        if errors:
            ransac_means.append(f"{method.upper()} {_mean(errors):.2f} px")
    if ransac_means:
        lines.append(
            "- Mean RANSAC homography transfer error versus ground truth: "
            + "; ".join(ransac_means)
            + ". Lower is a better two-frame VO motion."
        )
    vo_parts: list[str] = []
    for method in _METHODS:
        group = [row for row in rows if row.method == method]
        rotation = median_or_none(_vo_values(group, "rotation"))
        if group and rotation is not None:
            vo_parts.append(
                f"{method.upper()} {_vo_success(group):.0%} success, "
                f"{rotation:.2f} deg median rotation error"
            )
        elif group:
            vo_parts.append(f"{method.upper()} 0% success")
    if vo_parts:
        lines.append("- Two-frame PnP VO versus ground truth: " + "; ".join(vo_parts) + ".")
    hog_audits = [row for row in match_rows if row.method == "hog"]
    if match_rows:
        operating: list[str] = []
        for method in _METHODS:
            audits = [row for row in match_rows if row.method == method and row.ratio is not None]
            n_correct = sum(1 for row in audits if row.correct)
            kept = [row for row in audits if row.ratio is not None and row.ratio <= 0.8]
            correct = sum(1 for row in kept if row.correct)
            precision = correct / len(kept) if kept else 0.0
            recall = correct / n_correct if n_correct else 0.0
            operating.append(f"{method.upper()} P {precision:.3f} / R {recall:.3f}")
        lines.append(
            "- At the Lowe 0.8 operating point used for selection, ratio-only scores are "
            + "; ".join(operating)
            + "."
        )
    hog_ratio = median_or_none(_ratios(hog_audits, correct=True))
    hog_wrong = median_or_none(_ratios(hog_audits, correct=False))
    if hog_ratio is not None:
        lines.append(
            f"- HOG median Lowe ratio is {_md_float(hog_ratio)} on correct matches and "
            f"{_md_float(hog_wrong)} on wrong matches. On this planar batch, 0.8 still keeps "
            "almost every correct HOG pair."
        )
    hog_rows = [row for row in rows if row.method == "hog"]
    bfm_rows = [row for row in rows if row.method == "bfm"]
    if hog_rows and bfm_rows:
        hog_p = _pooled([row.correct for row in hog_rows], [row.matches for row in hog_rows])
        bfm_p = _pooled([row.correct for row in bfm_rows], [row.matches for row in bfm_rows])
        lines.append(
            f"- HOG and BFM share Shi-Tomasi points. Pooled precision is HOG {hog_p:.3f} versus "
            f"BFM {bfm_p:.3f} on this rigid planar batch."
        )
    sift_rows = [row for row in rows if row.method == "sift"]
    if sift_rows:
        lines.append(
            "- SIFT returns the most selected-correct points per pair "
            f"({_mean([float(row.selected_correct) for row in sift_rows]):.0f} mean). "
            "That is usable-observation count, not proof it is the most reliable descriptor."
        )
    lines.append(
        "- Selection threshold used here is Lowe ratio 0.8 and RANSAC 3 px. "
        "Cite those with the charts."
    )
    return lines


def _vo_success(rows: list[SimulatorRow]) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows if row.vo_rotation_error_deg is not None) / len(rows)


def _vo_values(rows: list[SimulatorRow], kind: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = {
            "rotation": row.vo_rotation_error_deg,
            "direction": row.vo_direction_error_deg,
            "translation": row.vo_translation_error_m,
        }[kind]
        if value is not None:
            values.append(value)
    return values


def _unique_pairs(rows: list[SimulatorRow]) -> list[SimulatorRow]:
    seen: dict[str, SimulatorRow] = {}
    for row in rows:
        if row.pair_id not in seen:
            seen[row.pair_id] = row
    return list(seen.values())


def _ratios(rows: list[MatchAuditRow], correct: bool) -> list[float]:
    values: list[float] = []
    for row in rows:
        if row.correct == correct and row.ratio is not None:
            values.append(row.ratio)
    return values


def _margins(rows: list[MatchAuditRow], correct: bool) -> list[float]:
    values: list[float] = []
    for row in rows:
        if row.correct == correct and row.margin is not None:
            values.append(row.margin)
    return values


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _pooled(numerators: list[int], denominators: list[int]) -> float:
    total = sum(denominators)
    return sum(numerators) / total if total else 0.0


def _md_float(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _tick(value: float) -> str:
    if abs(value) >= 10 or value == 0:
        return f"{value:.0f}"
    return f"{value:.2f}"


def _mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, object] = {}
    for key, item in cast(dict[object, object], value).items():
        if isinstance(key, str):
            result[key] = item
    return result
