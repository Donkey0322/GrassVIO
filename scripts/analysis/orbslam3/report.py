"""Summarize saved ORB-SLAM3 per-frame states and draw the observed trajectories."""

# Matplotlib and NumPy expose partially unknown stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from extract.repo import repo_root
from scripts.analysis.orbslam3.export import NS

STATES = {
    -1: "SYSTEM_NOT_READY",
    0: "NO_IMAGES_YET",
    1: "NOT_INITIALIZED",
    2: "OK",
    3: "RECENTLY_LOST",
    4: "LOST",
    5: "OK_KLT",
}
LOSS = {"RECENTLY_LOST", "LOST"}
INIT = {"SYSTEM_NOT_READY", "NO_IMAGES_YET", "NOT_INITIALIZED"}


@dataclass(frozen=True)
class Sample:
    frame: int
    stamp: int
    paired: bool
    index: int | None
    skip: str
    state: str | None = None
    state_code: int | None = None
    time_ms: float | None = None
    map_id: int | None = None
    resets: int | None = None
    position: tuple[float, float, float] | None = None

    @property
    def map_key(self) -> tuple[int | None, int | None]:
        return self.map_id, self.resets


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _optional_int(text: str) -> int | None:
    return int(text) if text else None


def load_samples(mapping: Path, tracker: Path | None) -> list[Sample]:
    actual = _rows(tracker) if tracker is not None else []
    by_index: dict[int, dict[str, str]] = {}
    for index, row in enumerate(actual):
        if int(row["input_index"]) != index:
            raise ValueError("tracker input indices must be a consecutive prefix")
        by_index[index] = row

    samples: list[Sample] = []
    matched: set[int] = set()
    for row in _rows(mapping):
        frame, stamp = int(row["source_frame"]), int(row["timestamp_ns"])
        index = _optional_int(row["input_index"])
        base = (frame, stamp, bool(row["depth_timestamp_ns"]), index, row["skip_reason"])
        if index is None or index not in by_index:
            samples.append(Sample(*base))
            continue
        logged = by_index[index]
        if (int(logged["source_frame"]), int(logged["timestamp_ns"])) != (frame, stamp):
            raise ValueError(f"tracker row {index} differs from the exported frame mapping")
        if index in matched:
            raise ValueError(f"duplicate mapping for input {index}")
        matched.add(index)
        code = int(logged["state"])
        state = STATES.get(code, "UNKNOWN")
        if state != logged["state_name"]:
            raise ValueError(f"tracker row {index} has inconsistent state name and code")
        pos = None
        if logged["pose_valid"] == "1":
            x, y, z = float(logged["x_m"]), float(logged["y_m"]), float(logged["z_m"])
            if state != "OK" or not all(math.isfinite(v) for v in (x, y, z)):
                raise ValueError(f"invalid recorded pose for input {index}")
            pos = x, y, z
        samples.append(
            Sample(
                *base,
                state,
                code,
                float(logged["track_ms"]),
                _optional_int(logged["map_id"]),
                _optional_int(logged["active_map_resets"]),
                pos,
            )
        )
    if set(by_index) != matched:
        raise ValueError("tracker output contains inputs absent from frame_mapping.csv")
    return samples


def loss_intervals(samples: Sequence[Sample]) -> list[dict[str, object]]:
    """Report loss stretches and the next observed OK when source support stays continuous."""
    intervals: list[dict[str, object]] = []
    pending: list[dict[str, object]] = []
    start: Sample | None = None
    last: Sample | None = None
    last_ok: Sample | None = None
    count = 0
    for sample in [*samples, None]:
        adjacent = sample is not None and last is not None and sample.frame == last.frame + 1
        if (
            start is not None
            and last is not None
            and (not adjacent or sample is None or sample.state not in LOSS)
        ):
            event: dict[str, object] = {
                "first_loss_frame": start.frame,
                "first_loss_timestamp_ns": start.stamp,
                "last_loss_frame": last.frame,
                "last_loss_timestamp_ns": last.stamp,
                "observed_loss_frames": count,
                "first_to_last_loss_s": (last.stamp - start.stamp) / NS,
                "previous_ok_map_id": last_ok.map_id if last_ok else None,
                "previous_ok_resets": last_ok.resets if last_ok else None,
                "recovery_frame": None,
                "recovery_timestamp_ns": None,
                "time_to_recovery_s": None,
                "recovery_map_id": None,
                "resumed_same_observed_map_generation": None,
            }
            intervals.append(event)
            pending.append(event)
            start, count = None, 0
        if not adjacent or sample is None or sample.state is None:
            pending.clear()
            last_ok = None
        if sample is None:
            break
        if sample.state in LOSS:
            if start is None:
                start = sample
            count += 1
        elif sample.state == "OK":
            for event in pending:
                event.update(
                    recovery_frame=sample.frame,
                    recovery_timestamp_ns=sample.stamp,
                    time_to_recovery_s=(sample.stamp - int(str(event["first_loss_timestamp_ns"])))
                    / NS,
                    recovery_map_id=sample.map_id,
                    resumed_same_observed_map_generation=(
                        (event["previous_ok_map_id"], event["previous_ok_resets"]) == sample.map_key
                        if event["previous_ok_map_id"] is not None
                        else None
                    ),
                )
            pending.clear()
            last_ok = sample
        last = sample
    return intervals


def map_events(samples: Sequence[Sample]) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    seen: set[int] = set()
    prior: Sample | None = None
    for sample in samples:
        if sample.map_id is None:
            continue
        kinds = []
        if sample.map_id not in seen:
            kinds.append("first_observation_of_map")
            seen.add(sample.map_id)
        if prior and sample.map_id != prior.map_id:
            kinds.append("active_map_changed")
        if prior and sample.resets != prior.resets:
            kinds.append("active_map_reset_applied")
        for kind in kinds:
            events.append(
                {
                    "frame": sample.frame,
                    "timestamp_ns": sample.stamp,
                    "event": kind,
                    "map_id": sample.map_id,
                    "previous_map_id": prior.map_id if prior else None,
                    "reset_count": sample.resets,
                    "previous_reset_count": prior.resets if prior else None,
                }
            )
        prior = sample
    return events


def pose_chunks(samples: Sequence[Sample]) -> list[list[Sample]]:
    chunks: list[list[Sample]] = []
    for sample in samples:
        if sample.position is None or sample.map_id is None:
            continue
        last = chunks[-1][-1] if chunks else None
        if last and sample.frame == last.frame + 1 and sample.map_key == last.map_key:
            chunks[-1].append(sample)
        else:
            chunks.append([sample])
    return chunks


def _final_poses(
    path: Path, stamps: list[int], origin: int
) -> tuple[dict[int, tuple[float, float, float]], int | None]:
    """Match final TUM timestamps (printed to microseconds) to submitted frames."""
    matched: dict[int, tuple[float, float, float]] = {}
    if not path.is_file():
        return matched, None
    count = 0
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        timestamp, *pose = line.split()
        if len(pose) != 7 or not all(math.isfinite(float(value)) for value in pose):
            raise ValueError(f"invalid TUM pose in {path}")
        stamp = int(Decimal(timestamp) * NS) + origin
        index = bisect_left(stamps, stamp)
        nearest = min(
            (s for s in stamps[max(0, index - 1) : index + 1]),
            key=lambda s: abs(s - stamp),
            default=None,
        )
        if nearest is not None and abs(nearest - stamp) <= 1000:
            matched[nearest] = (float(pose[0]), float(pose[1]), float(pose[2]))
        count += 1
    return matched, count


def _metrics(
    samples: Sequence[Sample], final: set[int], status: str, label: str, final_available: bool
) -> dict[str, object]:
    counts = Counter(sample.state for sample in samples)
    submitted = len(samples) - counts[None]
    ok = counts["OK"]
    initialized = sum(counts[state] for state in INIT)
    lost = sum(counts[state] for state in LOSS)
    available = submitted > 0
    return {
        "segment": label,
        "run_status": status,
        "source_rgb": len(samples),
        "first_frame": samples[0].frame if samples else None,
        "last_frame": samples[-1].frame if samples else None,
        "timestamp_paired": sum(s.paired for s in samples),
        "exported": sum(s.index is not None for s in samples),
        "submitted": submitted,
        "not_submitted": counts[None],
        "ok": ok if available else None,
        "not_initialized": initialized if available else None,
        "recently_lost": counts["RECENTLY_LOST"] if available else None,
        "lost": counts["LOST"] if available else None,
        "other_or_unknown": submitted - ok - initialized - lost if available else None,
        "ok_over_submitted": ok / submitted if submitted else None,
        "ok_over_source_rgb": ok / len(samples) if available and samples else None,
        "final_pose_count": sum(s.stamp in final for s in samples) if final_available else None,
        "final_pose_over_source_rgb": (
            sum(s.stamp in final for s in samples) / len(samples)
            if final_available and samples
            else None
        ),
    }


def _csv(path: Path, rows: Sequence[dict[str, Any]], fields: list[str] | None = None) -> None:
    if fields is None and not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _figures(
    run: Path,
    name: str,
    samples: Sequence[Sample],
    segments: list[dict[str, str]],
    revisits: list[dict[str, str]],
    losses: list[dict[str, object]],
) -> None:
    figure, axis = plt.subplots(figsize=(11, 4.3), layout="constrained")
    for segment in segments:
        if segment["wind"] == "visible_wind":
            axis.axvspan(
                int(segment["start_frame"]),
                int(segment["end_frame"]),
                color="#dbeafe",
                label="Visible wind",
            )
    revisit_label = "Manually reviewed revisit"
    for revisit in revisits:
        for key in ("first_frame", "second_frame"):
            if revisit[key]:
                axis.axvline(
                    int(revisit[key]),
                    color="#64748b",
                    linestyle=":",
                    linewidth=1,
                    label=revisit_label,
                )
                revisit_label = "_nolegend_"
    labels = ["NOT_SUBMITTED", *STATES.values(), "UNKNOWN"]
    for index, label in enumerate(labels):
        xs = [s.frame for s in samples if (s.state or "NOT_SUBMITTED") == label]
        if xs:
            axis.scatter(
                xs, [index] * len(xs), s=9, color="#be123c" if label in LOSS else "#13569c"
            )
    if losses:
        xs = [int(str(interval["first_loss_frame"])) for interval in losses]
        ys = [labels.index(str(next(s.state for s in samples if s.frame == frame))) for frame in xs]
        axis.scatter(xs, ys, marker="x", color="#881337", label="Loss onset", zorder=4)
    recovered = {int(str(e["recovery_frame"])) for e in losses if e["recovery_frame"] is not None}
    if recovered:
        axis.scatter(
            sorted(recovered),
            [labels.index("OK")] * len(recovered),
            marker="D",
            s=20,
            color="#15803d",
            label="Tracking resumed",
        )
    axis.set_yticks(range(len(labels)), labels)
    axis.set(xlabel="Source RGB frame", title=f"{name} · ORB-SLAM3 RGB-D tracking")
    if axis.get_legend_handles_labels()[0]:
        axis.legend(loc="upper right")
    figure.savefig(run / "tracking_timeline.png", dpi=160)
    plt.close(figure)

    chunks = pose_chunks(samples)
    if not chunks:
        return
    keys = list(dict.fromkeys(chunk[0].map_key for chunk in chunks))
    figure, axes = plt.subplots(
        len(keys), 2, figsize=(10, 4.0 * len(keys)), squeeze=False, layout="constrained"
    )
    for index, key in enumerate(keys):
        selected = [chunk for chunk in chunks if chunk[0].map_key == key]
        for axis, vertical in zip(axes[index], (1, 2), strict=True):
            component = "Y" if vertical == 1 else "Z"
            for chunk in selected:
                points = np.array([s.position for s in chunk], dtype=float)
                axis.plot(
                    points[:, 0],
                    points[:, vertical],
                    color=f"C{index % 10}",
                    marker=".",
                    markersize=2,
                )
            axis.set(
                xlabel="Map X (m)",
                ylabel=f"Map {component} (m)",
                title=f"Map {key[0]}, resets {key[1]} · X{component}",
            )
            axis.set_aspect("equal", adjustable="datalim")
            axis.grid(alpha=0.2)
    figure.suptitle(f"{name} · Native ORB-SLAM3 camera centers (online)")
    internal = run / "internal"
    internal.mkdir(exist_ok=True)
    figure.savefig(internal / "online_native_map_trajectory.png", dpi=160)
    plt.close(figure)


def report(export: Path, run: Path) -> dict[str, Any]:
    manifest = json.loads((export / "export_manifest.json").read_text())
    execution = json.loads((run / "run_manifest.json").read_text())
    name = str(manifest["dataset"])
    status = str(execution["status"])
    tracker = run / "tracker.csv"
    samples = load_samples(export / "frame_mapping.csv", tracker if tracker.is_file() else None)
    labels = repo_root() / "data" / "recording_labels"
    segments = [r for r in _rows(labels / "segments.csv") if r["recording"] == name]
    revisits = [r for r in _rows(labels / "revisits.csv") if r["recording"] == name]
    stamps = sorted(s.stamp for s in samples if s.state is not None)
    final_error = None
    try:
        final_positions, final_count = _final_poses(
            run / "CameraTrajectory.txt", stamps, int(manifest["time_origin_ns"])
        )
    except (OSError, ValueError, InvalidOperation) as error:
        final_positions, final_count = {}, None
        final_error = str(error)
    final = set(final_positions)
    losses = loss_intervals(samples)
    maps = map_events(samples)
    raw_log = run / "runner.log"
    creations = []
    loop_detections = []
    if raw_log.is_file():
        for line_number, line in enumerate(raw_log.read_text(errors="replace").splitlines(), 1):
            match = re.fullmatch(r"Creation of new map with id: (\d+)", line.strip())
            if match:
                creations.append({"map_id": int(match[1]), "runner_log_line": line_number})
            if line.strip() == "*Loop detected":
                loop_detections.append({"runner_log_line": line_number})
    total = _metrics(samples, final, status, "all", final_count is not None)
    statistics = [total]
    for segment in segments:
        first, last = int(segment["start_frame"]), int(segment["end_frame"])
        statistics.append(
            _metrics(
                [s for s in samples if first <= s.frame <= last],
                final,
                status,
                f"{first}–{last} {segment['wind']} / {segment['lighting']}",
                final_count is not None,
            )
        )
    recovery_count = sum(loss["recovery_frame"] is not None for loss in losses)
    by_frame = {sample.frame: sample for sample in samples}
    map_keys = {sample.map_key for sample in samples if sample.position is not None}
    revisit_estimates: list[dict[str, object]] = []
    for label in revisits:
        if not label["first_frame"] or not label["second_frame"]:
            continue
        first, second = int(label["first_frame"]), int(label["second_frame"])
        a, b = by_frame.get(first), by_frame.get(second)
        online_m, final_m = None, None
        if (
            a
            and b
            and a.position
            and b.position
            and a.map_id is not None
            and a.map_key == b.map_key
        ):
            online_m = math.dist(a.position, b.position)
            if len(map_keys) == 1 and a.stamp in final and b.stamp in final:
                final_m = math.dist(final_positions[a.stamp], final_positions[b.stamp])
        revisit_estimates.append(
            {
                "source_frames": [first, second],
                "online_endpoint_distance_m": online_m,
                "final_tum_endpoint_distance_m": final_m,
            }
        )
    result: dict[str, Any] = {
        "dataset": name,
        "run_status": status,
        "overall": total,
        "segments": statistics[1:],
        "first_ok_frame": next((s.frame for s in samples if s.state == "OK"), None),
        "loss_intervals": len(losses) if stamps else None,
        "first_loss": losses[0] if losses else None,
        "longest_observed_loss": max(
            losses, key=lambda event: float(str(event["first_to_last_loss_s"])), default=None
        ),
        "loss_intervals_with_recovery": recovery_count if stamps else None,
        "map_events": maps,
        "loop_detection_events": loop_detections if raw_log.is_file() else "unavailable",
        "loop_correction_events": "unavailable",
        "loop_detection_timing": "The upstream console message does not carry a timestamp.",
        "map_creation_events": creations if raw_log.is_file() else "unavailable",
        "map_creation_timing": "The upstream console message does not carry a timestamp.",
        "observed_active_map_resets": max((s.resets or 0 for s in samples), default=0)
        if stamps
        else None,
        "reviewed_revisit_estimates": revisit_estimates,
        "final_camera_tum_rows": final_count,
        "final_camera_tum_error": final_error,
        "final_timestamp_matches": len(final) if final_count is not None else None,
        "pose_convention": "Twc camera center in the native observed map at tracking time",
        "tracking_interpretation": (
            "Coverage uses tracker states. Grass recordings have no ground truth."
        ),
    }
    _csv(run / "summary.csv", statistics)
    _csv(
        run / "tracking_frames.csv",
        [
            {**asdict(s), "final_pose": s.stamp in final if final_count is not None else None}
            for s in samples
        ],
    )
    _csv(run / "loss_intervals.csv", losses)
    _csv(run / "map_events.csv", maps)
    if stamps:
        _figures(run, name, samples, segments, revisits, losses)
    from scripts.analysis.orbslam3.compare_sift import RECORDINGS, compare

    if name in RECORDINGS and status == "complete":
        try:
            compare(repo_root(), name, run / "world", run_dir=run, export_dir=export)
        except (OSError, ValueError, KeyError) as error:
            result["world_trajectory_blocker"] = str(error)
        else:
            result["world_trajectory"] = "world/orbslam3_world.csv"
    else:
        result["world_trajectory_blocker"] = (
            f"{name}: requires a completed run and a verified GrassVIO SIFT world anchor"
        )
    (run / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args(argv)
    result = report(args.input, args.run)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
