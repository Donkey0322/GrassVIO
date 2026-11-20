"""Aggregate drift and noise detection results and generate report figures.

Reads the per-recording ``explore_report.json`` (noise) and
``drift_check.csv`` (chain-vs-direct) files under ``dataset/``, writes a
``summary.csv``, and produces the figures used by the drift/noise report.

Run with a Python that has numpy + matplotlib (C:\\Python314\\python.exe)::

    python scripts\\make_drift_noise_report.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import cast

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "dataset"
OUT = REPO / "grassvio-tools" / "drift-noise-report"
OUT.mkdir(parents=True, exist_ok=True)

ACCEL = "/device_0/sensor_2/Accel_0/imu/data"
GYRO = "/device_0/sensor_2/Gyro_0/imu/data"
DEPTH = "/device_0/sensor_0/Depth_0/image/data"


def classify_drift(slope: float | None) -> str:
    if slope is None or math.isnan(slope):
        return "n/a"
    if slope < 0.9:
        return "noise"
    if slope < 1.5:
        return "marginal"
    return "drift"


def classify_noise(acc_std: float, spikes: int) -> str:
    if spikes >= 10:
        return "spikes"
    if acc_std < 0.1:
        return "low"
    return "normal"


def load_noise(stem: str) -> tuple[float, int, float]:
    path = DATASET / stem / "explore_report.json"
    report = json.loads(path.read_text())
    accel = report["streams"][ACCEL]["accel"]
    gyro = report["streams"][GYRO]["gyro"]
    depth = report["streams"][DEPTH]["depth_validity"]
    spikes = sum(gyro["axes"][axis]["n_spikes_over_6sigma"] for axis in "xyz")
    return (
        float(accel["magnitude"]["std"]),
        int(spikes),
        float(depth["valid_fraction_mean"]),
    )


def load_drift(stem: str) -> tuple[float, float, int]:
    path = DATASET / stem / "drift_check.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    steps: list[float] = []
    errors: list[float] = []
    all_errors: list[float] = []
    for row in rows:
        if row["direct_ok"] != "1":
            continue
        value = float(row["error_median_px"])
        all_errors.append(value)
        if value > 0:
            steps.append(float(row["step"]))
            errors.append(value)
    if len(steps) >= 3:
        slope, _ = np.polyfit(np.log(steps), np.log(errors), 1)
        slope = float(slope)
    else:
        slope = float("nan")
    max_error = float(max(all_errors)) if all_errors else 0.0
    return slope, max_error, len(all_errors)


def load_drift_onset(stem: str) -> dict[str, object]:
    """Read the per-timestamp IMU drift onset produced by ``imu-drift``."""
    path = DATASET / stem / "drift_summary.json"
    if not path.is_file():
        path = REPO / "out" / "analysis" / "imu" / "drift" / stem / "drift_summary.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def load_raw_anomalies(stem: str) -> dict[str, object]:
    """Read raw gyro/accelerometer anomaly results produced by ``imu-drift``."""
    path = DATASET / stem / "raw_anomaly_summary.json"
    if not path.is_file():
        path = REPO / "out" / "analysis" / "imu" / "drift" / stem / "raw_anomaly_summary.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def _nested(data: object, *keys: str) -> object:
    value = data
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = cast(dict[str, object], value).get(key)
    return value


def _rounded(value: object, digits: int) -> object:
    return round(value, digits) if isinstance(value, (int, float)) else ""


def _first_onset(events: list[dict[str, object]], stream: str) -> object:
    for event in events:
        if event.get("stream") == stream and event.get("anomaly_type") == "bias_shift":
            return event.get("t_s", "")
    return ""


def collect() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for stem_dir in sorted(p for p in DATASET.iterdir() if p.is_dir()):
        stem = stem_dir.name
        if not (stem_dir / "explore_report.json").exists():
            continue
        if not (stem_dir / "drift_check.csv").exists():
            continue
        acc_std, spikes, depth_valid = load_noise(stem)
        slope, max_error, n_valid = load_drift(stem)
        onset = load_drift_onset(stem)
        raw = load_raw_anomalies(stem)
        events_value = raw.get("events")
        counts_value = raw.get("counts")
        raw_events = (
            cast(list[dict[str, object]], events_value) if isinstance(events_value, list) else []
        )
        raw_counts = cast(dict[str, object], counts_value) if isinstance(counts_value, dict) else {}
        slope_value = None if math.isnan(slope) else slope
        records.append(
            {
                "recording": stem,
                "accel_std_ms2": round(acc_std, 4),
                "gyro_spikes": spikes,
                "depth_valid_fraction": round(depth_valid, 3),
                "drift_slope": round(slope, 3) if slope == slope else "",
                "drift_status": classify_drift(slope_value),
                "noise_status": classify_noise(acc_std, spikes),
                "max_error_px": round(max_error, 2),
                "direct_pairs_valid": n_valid,
                "drift_onset_t_s": onset.get("onset_t_s", ""),
                "drift_onset_frame": onset.get("onset_frame", ""),
                "drift_onset_timestamp_ns": onset.get("onset_timestamp_ns", ""),
                "drift_onset_z_margin": _rounded(onset.get("onset_z_margin"), 2),
                "drift_horizon_t_s": onset.get("horizon_t_s", ""),
                "drift_max_position_error_m": onset.get("max_position_error_m", ""),
                "drift_max_z_score": _rounded(onset.get("max_z_score"), 2),
                "drift_growth_exponent": _rounded(_nested(onset, "growth", "loglog_exponent"), 2),
                "drift_attitude_share": _rounded(
                    _nested(onset, "attitude_ablation", "attitude_share"), 2
                ),
                "drift_quiet_window_still": _nested(onset, "initial_state", "quiet_window_static"),
                "raw_bias_observable": raw.get("bias_observable", ""),
                "raw_gyro_bias_shift_onset_t_s": _first_onset(raw_events, "gyro"),
                "raw_accel_bias_shift_onset_t_s": _first_onset(raw_events, "accel"),
                "raw_gyro_glitches": raw_counts.get("gyro_glitches", ""),
                "raw_accel_glitches": raw_counts.get("accel_glitches", ""),
                "raw_gyro_motion_impulses": raw_counts.get("gyro_motion_impulses", ""),
                "raw_accel_motion_impulses": raw_counts.get("accel_motion_impulses", ""),
            }
        )
    return records


def write_summary(records: list[dict[str, object]]) -> None:
    path = OUT / "summary.csv"
    fields = [
        "recording",
        "accel_std_ms2",
        "gyro_spikes",
        "depth_valid_fraction",
        "drift_slope",
        "drift_status",
        "noise_status",
        "max_error_px",
        "direct_pairs_valid",
        "drift_onset_t_s",
        "drift_onset_frame",
        "drift_onset_timestamp_ns",
        "drift_onset_z_margin",
        "drift_horizon_t_s",
        "drift_max_position_error_m",
        "drift_max_z_score",
        "drift_growth_exponent",
        "drift_attitude_share",
        "drift_quiet_window_still",
        "raw_bias_observable",
        "raw_gyro_bias_shift_onset_t_s",
        "raw_accel_bias_shift_onset_t_s",
        "raw_gyro_glitches",
        "raw_accel_glitches",
        "raw_gyro_motion_impulses",
        "raw_accel_motion_impulses",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def fig_drift_slope(records: list[dict[str, object]]) -> None:
    rows = [r for r in records if r["drift_slope"] != ""]
    rows = sorted(rows, key=lambda r: float(r["drift_slope"]), reverse=True)
    names = [r["recording"] for r in rows]
    slopes = [float(r["drift_slope"]) for r in rows]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(names, slopes, color="#4c72b0")
    ax.axhline(1.0, color="#c44e52", ls="--", lw=1, label="drift threshold (slope=1)")
    ax.axhline(0.5, color="#999999", ls=":", lw=1, label="noise floor (slope=0.5)")
    ax.set_ylabel("log-log slope of chain-vs-direct error")
    ax.set_title("Drift slope by recording")
    ax.legend()
    plt.xticks(rotation=90, fontsize=6)
    plt.tight_layout()
    fig.savefig(OUT / "fig1_drift_slope.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_noise(records: list[dict[str, object]]) -> None:
    rows = sorted(records, key=lambda r: r["recording"])
    names = [r["recording"] for r in rows]
    acc = [r["accel_std_ms2"] for r in rows]
    spikes = [r["gyro_spikes"] for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    axes[0].bar(names, acc, color="#55a868")
    axes[0].set_ylabel("accelerometer magnitude std (m/s^2)")
    axes[0].set_title("Accelerometer spread by recording")
    axes[1].bar(names, spikes, color="#c44e52")
    axes[1].set_ylabel("gyro samples beyond 6 sigma")
    axes[1].set_title("Gyro outlier spikes by recording")
    for ax in axes:
        plt.setp(ax.get_xticklabels(), rotation=90, fontsize=6)
    plt.tight_layout()
    fig.savefig(OUT / "fig2_noise.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_error_growth(examples: tuple[str, ...]) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for stem in examples:
        path = DATASET / stem / "drift_check.csv"
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        steps = [float(r["step"]) for r in rows if r["direct_ok"] == "1"]
        errors = [float(r["error_median_px"]) for r in rows if r["direct_ok"] == "1"]
        ax.plot(steps, errors, "o-", ms=3, label=stem)
    ax.set_xlabel("step k")
    ax.set_ylabel("chain-vs-direct error (px)")
    ax.set_title("Error growth examples")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(OUT / "fig3_error_growth.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_scatter(records: list[dict[str, object]]) -> None:
    rows = [r for r in records if r["drift_slope"] != ""]
    x = [r["accel_std_ms2"] for r in rows]
    y = [float(r["drift_slope"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y, s=30)
    ax.axhline(1.0, color="#c44e52", ls="--", lw=1, label="drift threshold")
    ax.set_xlabel("accelerometer magnitude std (m/s^2)")
    ax.set_ylabel("drift slope")
    ax.set_title("Noise spread vs drift slope")
    ax.legend()
    plt.tight_layout()
    fig.savefig(OUT / "fig4_noise_vs_drift.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_colored_table(records: list[dict[str, object]]) -> None:
    rows = sorted(records, key=lambda r: r["recording"])
    keys = [
        "recording",
        "drift_slope",
        "drift_status",
        "accel_std_ms2",
        "gyro_spikes",
        "noise_status",
        "max_error_px",
    ]
    headers = [
        "Recording",
        "Drift slope",
        "Drift status",
        "Accel std",
        "Gyro spikes",
        "Noise status",
        "Max err (px)",
    ]
    drift_bg = {
        "noise": "#d9ead3",
        "marginal": "#fff2cc",
        "drift": "#f4cccc",
        "n/a": "#eeeeee",
    }
    noise_bg = {
        "low": "#d9ead3",
        "normal": "#cfe2f3",
        "spikes": "#f4cccc",
    }
    cell_text = [[str(r[key]) for key in keys] for r in rows]
    cell_colours = []
    for r in rows:
        row_colours = []
        for key in keys:
            if key == "drift_status":
                row_colours.append(drift_bg.get(r["drift_status"], "#ffffff"))
            elif key == "noise_status":
                row_colours.append(noise_bg.get(r["noise_status"], "#ffffff"))
            else:
                row_colours.append("#ffffff")
        cell_colours.append(row_colours)

    n = len(rows)
    fig, ax = plt.subplots(figsize=(11, max(6.0, 0.32 * n + 1.5)))
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        colLabels=headers,
        cellColours=cell_colours,
        colColours=["#d9d9d9"] * len(headers),
        loc="upper center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6.5)
    table.scale(1, 1.4)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#bbbbbb")
    plt.tight_layout()
    fig.savefig(OUT / "summary_colored.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_html(records: list[dict[str, object]]) -> None:
    rows = sorted(records, key=lambda r: r["recording"])
    keys = [
        "recording",
        "drift_slope",
        "drift_status",
        "accel_std_ms2",
        "gyro_spikes",
        "noise_status",
        "max_error_px",
    ]
    headers = [
        "Recording",
        "Drift slope",
        "Drift status",
        "Accel std",
        "Gyro spikes",
        "Noise status",
        "Max err (px)",
    ]
    drift_bg = {
        "noise": "#c8e6c9",
        "marginal": "#fff59d",
        "drift": "#ff8a80",
        "n/a": "#eceff1",
    }
    noise_bg = {
        "low": "#c8e6c9",
        "normal": "#90caf9",
        "spikes": "#ff8a80",
    }
    lines = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>Drift and noise summary</title>",
        "<style>",
        "body{font-family:Segoe UI,Arial,sans-serif;margin:24px;}",
        "h2{font-weight:600;}",
        "table{border-collapse:collapse;font-size:13px;}",
        "th,td{border:1px solid #ccc;padding:4px 8px;text-align:center;}",
        "th{background:#f0f0f0;}",
        "</style></head><body>",
        "<h2>Drift and noise summary</h2>",
        "<table><thead><tr>",
    ]
    for h in headers:
        lines.append(f"<th>{h}</th>")
    lines.append("</tr></thead><tbody>")
    for r in rows:
        lines.append("<tr>")
        for key in keys:
            style = ""
            if key == "drift_status":
                style = f" style='background:{drift_bg.get(r['drift_status'], '#fff')}'"
            elif key == "noise_status":
                style = f" style='background:{noise_bg.get(r['noise_status'], '#fff')}'"
            lines.append(f"<td{style}>{r[key]}</td>")
        lines.append("</tr>")
    lines.append("</tbody></table></body></html>")
    (OUT / "summary_colored.html").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    records = collect()
    write_summary(records)
    fig_drift_slope(records)
    fig_noise(records)
    fig_error_growth(("20261106_084852", "20261030_174818", "20261026_173250"))
    fig_scatter(records)
    fig_colored_table(records)
    write_html(records)
    print(f"wrote {OUT}")
    print(f"recordings: {len(records)}")


if __name__ == "__main__":
    main()
