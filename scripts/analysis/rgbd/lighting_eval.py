"""Score the four descriptors on one geometric warp under fixed lighting conditions.

Every condition reuses the same source frames and the same combined camera
motion. Only the simulated target RGB differs. The batches come from
``channels.rgbd.simulation.camera_motion --combined`` and the scores from
``channels.rgbd.method.evaluate``, both unchanged.

Before any score is written the run checks that source RGB, depth, geometry
depth, valid mask, timestamps, pose, and homography are identical across the
conditions of a recording. A mismatch stops the run.
"""

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shlex
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from channels.rgbd.method import evaluate
from channels.rgbd.method.registry import METHOD_NAMES, match_method
from channels.rgbd.simulation import camera_motion
from channels.rgbd.simulation.photometric import PhotometricPerturbation, apply

REPO = Path(__file__).resolve().parents[3]
EXTRACT = REPO / "out" / "extract"
SIMULATION = REPO / "out" / "simulation" / "rgbd" / "lighting"
ANALYSIS = REPO / "out" / "analysis" / "rgbd" / "method" / "lighting"
CLEAN = "clean"
BOOTSTRAP_SEED = 0
BOOTSTRAP_DRAWS = 2000
CODE = (
    "scripts/analysis/rgbd/lighting_eval.py",
    "src/channels/rgbd/simulation/camera_motion.py",
    "src/channels/rgbd/simulation/photometric.py",
    "src/channels/rgbd/simulation/render.py",
    "src/channels/rgbd/method/evaluate.py",
    "src/channels/rgbd/method/selection.py",
    "src/channels/rgbd/pose/pnp.py",
)


@dataclass(frozen=True)
class Condition:
    """One frozen lighting condition and the simulator flags that produce it."""

    name: str
    label: str
    settings: PhotometricPerturbation
    flags: tuple[str, ...]


CONDITIONS = (
    Condition(CLEAN, "Clean target", PhotometricPerturbation(), ()),
    Condition(
        "global_dimming",
        "Global dimming",
        PhotometricPerturbation(gain=0.8),
        ("--intensity-gain", "0.8"),
    ),
    Condition(
        "soft_shadow",
        "Local shadow, soft edge",
        PhotometricPerturbation(
            shadow_gain=0.65,
            shadow_center=(0.35, 0.45),
            shadow_radius=(0.35, 0.40),
            shadow_softness=0.20,
        ),
        (
            "--shadow-gain", "0.65",
            "--shadow-center", "0.35", "0.45",
            "--shadow-radius", "0.35", "0.40",
            "--shadow-softness", "0.20",
        ),
    ),
    Condition(
        "hard_shadow",
        "Local shadow, hard edge",
        PhotometricPerturbation(
            shadow_gain=0.55,
            shadow_center=(0.28, 0.50),
            shadow_radius=(0.32, 0.55),
            shadow_softness=0.0,
        ),
        (
            "--shadow-gain", "0.55",
            "--shadow-center", "0.28", "0.50",
            "--shadow-radius", "0.32", "0.55",
            "--shadow-softness", "0",
        ),
    ),
)  # fmt: skip


@dataclass(frozen=True)
class Profile:
    """Which recordings, how many source frames each, and which conditions."""

    recordings: tuple[str, ...]
    count: int
    conditions: tuple[str, ...]


PROFILES = {
    "smoke": Profile(("20260926_102608b",), 2, (CLEAN, "soft_shadow")),
    "full": Profile(
        ("20260926_102608b", "20260926_155419", "20261007_075947"),
        10,
        tuple(condition.name for condition in CONDITIONS),
    ),
}

ROW_FIELDS = (
    "recording",
    "source_frame",
    "condition",
    "method",
    "detected_target",
    "repeatability",
    "matches",
    "correct",
    "precision",
    "selected",
    "selected_correct",
    "selected_precision",
    "pose_returned",
    "pose_inliers",
    "rotation_error_deg",
    "translation_error_m",
)
SUMMARY_FIELDS = (
    "scope",
    "condition",
    "method",
    "pairs",
    "mean_repeatability",
    "mean_precision",
    "mean_selected_precision",
    "precision_change",
    "precision_change_low",
    "precision_change_high",
    "selected_precision_change",
    "pose_attempted",
    "pose_returned",
    "median_rotation_error_deg",
    "median_translation_error_m",
)
SHARE_FIELDS = (
    "recording",
    "condition",
    "method",
    "pairs",
    "region_share_of_valid_area",
    "clean_share_in_region",
    "condition_share_in_region",
)


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="smoke")
    args = parser.parse_args(arguments)
    profile = PROFILES[args.profile]
    recordings = profile.recordings
    count = profile.count
    conditions = [condition for condition in CONDITIONS if condition.name in profile.conditions]

    simulation = SIMULATION / args.profile
    analysis = ANALYSIS / args.profile
    for folder in (simulation, analysis):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)

    commands: list[str] = []
    frames: dict[str, list[int]] = {}
    for recording in recordings:
        dataset = EXTRACT / recording
        for condition in conditions:
            batch = simulation / recording / condition.name
            options = ["--count", str(count), "--combined", *condition.flags]
            commands.append(
                shlex.join(
                    [
                        "python",
                        "-m",
                        "channels.rgbd.simulation.camera_motion",
                        str(dataset.relative_to(REPO)),
                        "--out",
                        str(batch.relative_to(REPO)),
                        *options,
                    ]  # fmt: skip
                )
            )
            camera_motion.main([str(dataset), "--out", str(batch), *options])
        frames[recording] = _source_frames(simulation / recording / CLEAN)

    checks = {recording: verify(simulation / recording, conditions) for recording in recordings}
    (analysis / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")

    rows: list[dict[str, str]] = []
    for recording in recordings:
        for condition in conditions:
            cell = simulation / recording / condition.name / "combined"
            table = analysis / recording / condition.name / "results.csv"
            commands.append(
                shlex.join(
                    [
                        "python",
                        "-m",
                        "channels.rgbd.method.evaluate",
                        str(cell.relative_to(REPO)),
                        "--output",
                        str(table.relative_to(REPO)),
                    ]  # fmt: skip
                )
            )
            evaluate.run_manifest(cell, output=table, quiet=True)
            rows.extend(_rows(table, recording, condition.name))
            print(f"scored {recording} {condition.name}", file=sys.stderr)

    _write(analysis / "pairs.csv", ROW_FIELDS, rows)
    summary = summarize(rows, recordings, [condition.name for condition in conditions])
    _write(analysis / "summary.csv", SUMMARY_FIELDS, summary)
    _write(
        analysis / "detection_share.csv",
        SHARE_FIELDS,
        detection_share(simulation, recordings, conditions),
    )
    (analysis / "commands.txt").write_text("\n".join(commands) + "\n")
    motion = camera_motion.combined_motion()
    manifest = {
        "profile": args.profile,
        "command": shlex.join(["python", "-m", "scripts.analysis.rgbd.lighting_eval", *arguments]),
        "recordings": list(recordings),
        "source_frames": frames,
        "frame_rule": f"{count} evenly spaced indices per recording (camera_motion.pick_frames)",
        "motion": {"name": motion.name, "xyz_m": motion.xyz, "rpy_deg": motion.rpy},
        "height_m": 1.0,
        "conditions": [
            {
                "name": condition.name,
                "label": condition.label,
                "photometric": condition.settings.as_dict(),
                "flags": list(condition.flags),
            }
            for condition in conditions
        ],
        "scoring": {
            "tolerance_px": 3.0,
            "repeatability": "source detections with a target detection within tolerance",
            "precision": "correct / matches before the ratio test",
            "selected_precision": "correct / selected after the ratio test and homography RANSAC",
            "pose": "PnP on ratio-test matches with source depth; returned means a pose came back",
            "detection_share": "target detections inside the shadowed region, where the "
            "shadow removes more than half of its full depth; clean versus the condition",
        },
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "draws": BOOTSTRAP_DRAWS,
            "unit": "source frame, resampled inside each recording",
            "interval": "2.5 to 97.5 percentile of the mean paired change",
        },
        "code_sha256": {name: _sha256(REPO / name) for name in CODE},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
    }
    (analysis / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {analysis.relative_to(REPO)}: {len(rows)} rows")
    return 0


def verify(root: Path, conditions: list[Condition]) -> dict[str, object]:
    """Check that only the simulated target RGB differs between conditions."""
    reference = root / CLEAN / "combined"
    truth = _truth(reference)
    targets = [int(frame["index"]) for frame in truth if not frame["source"]]
    sources = [int(frame["index"]) for frame in truth if frame["source"]]
    names = {int(path.stem): path.name for path in sorted((reference / "rgb").glob("*.png"))}
    shared = [
        *(f"rgb/{names[index]}" for index in sources),
        *(
            f"{folder}/{name}"
            for folder in ("depth", "geometry_depth", "valid_mask")
            for name in names.values()
        ),
        "rgb_timestamps.csv",
        "depth_timestamps.csv",
    ]
    per_condition: dict[str, object] = {}
    for condition in conditions:
        cell = root / condition.name / "combined"
        for name in shared:
            if _sha256(cell / name) != _sha256(reference / name):
                raise SystemExit(f"{cell / name} differs from the clean condition")
        other = _truth(cell)
        if _geometry(other) != _geometry(truth):
            raise SystemExit(f"{cell} ground truth differs from the clean condition")
        recorded = [frame["photometric"] for frame in other if not frame["source"]]
        if any(value != condition.settings.as_dict() for value in recorded):
            raise SystemExit(f"{cell} recorded photometric settings drifted")
        changed: list[float] = []
        ratios: list[float] = []
        for index in targets:
            clean = _image(reference / "rgb" / names[index])
            image = _image(cell / "rgb" / names[index])
            mask = _image(reference / "valid_mask" / names[index], gray=True) > 0
            if not np.array_equal(image[~mask], clean[~mask]):
                raise SystemExit(f"{cell} changed pixels outside the valid mask at {index}")
            if not np.array_equal(image, apply(clean, condition.settings, mask)):
                raise SystemExit(f"{cell} target {index} is not the clean warp plus the setting")
            differs = np.any(image != clean, axis=2) & mask
            changed.append(float(differs.sum()) / float(mask.sum()))
            ratios.append(float(image[mask].mean()) / float(clean[mask].mean()))
        per_condition[condition.name] = {
            "shared_files_identical": True,
            "pose_and_homography_identical": True,
            "target_equals_clean_warp_plus_setting": True,
            "mean_changed_fraction_of_valid_pixels": round(float(np.mean(changed)), 6),
            "mean_intensity_ratio_to_clean": round(float(np.mean(ratios)), 6),
        }
    return {
        "pairs": len(targets),
        "shared_files_per_condition": len(shared),
        "conditions": per_condition,
    }


def detection_share(
    simulation: Path, recordings: tuple[str, ...], conditions: list[Condition]
) -> list[dict[str, str]]:
    """Where each detector places its target points, inside the shadow or outside it."""
    shadows = [condition for condition in conditions if condition.settings.shadow_gain != 1.0]
    output: list[dict[str, str]] = []
    for recording in recordings:
        truth = _truth(simulation / recording / CLEAN / "combined")
        names = {
            int(path.stem): path.name
            for path in sorted((simulation / recording / CLEAN / "combined" / "rgb").glob("*.png"))
        }
        pairs = [
            (int(frame["index"]) - 1, int(frame["index"])) for frame in truth if not frame["source"]
        ]
        points: dict[str, dict[str, list[np.ndarray]]] = {}
        for condition in (CLEAN, *(shadow.name for shadow in shadows)):
            rgb = simulation / recording / condition / "combined" / "rgb"
            per_method: dict[str, list[np.ndarray]] = {name: [] for name in METHOD_NAMES}
            for source, target in pairs:
                gray_a = _image(rgb / names[source], gray=True)
                gray_b = _image(rgb / names[target], gray=True)
                for name in METHOD_NAMES:
                    found = match_method(name, gray_a, gray_b)["points_b"]
                    per_method[name].append(
                        np.asarray([[point["x"], point["y"]] for point in found], dtype=np.float64)
                    )
            points[condition] = per_method
        masks = [
            _image(
                simulation / recording / CLEAN / "combined" / "valid_mask" / names[target],
                gray=True,
            )
            > 0
            for _, target in pairs
        ]
        for shadow in shadows:
            white = np.full(masks[0].shape, 255, dtype=np.uint8)
            region = (
                apply(white, shadow.settings) < 255.0 * (1.0 + shadow.settings.shadow_gain) / 2.0
            )
            area = float(np.mean([(region & mask).sum() / mask.sum() for mask in masks]))
            for name in METHOD_NAMES:
                output.append(
                    {
                        "recording": recording,
                        "condition": shadow.name,
                        "method": name,
                        "pairs": str(len(pairs)),
                        "region_share_of_valid_area": f"{area:.6f}",
                        "clean_share_in_region": _inside(points[CLEAN][name], region),
                        "condition_share_in_region": _inside(points[shadow.name][name], region),
                    }
                )
        print(f"located detections for {recording}", file=sys.stderr)
    return output


def _inside(frames: list[np.ndarray], region: np.ndarray) -> str:
    shares: list[float] = []
    for points in frames:
        if len(points) == 0:
            continue
        columns = np.clip(points[:, 0].astype(np.intp), 0, region.shape[1] - 1)
        rows = np.clip(points[:, 1].astype(np.intp), 0, region.shape[0] - 1)
        shares.append(float(region[rows, columns].mean()))
    return _mean(shares)


def summarize(
    rows: list[dict[str, str]], recordings: tuple[str, ...], conditions: list[str]
) -> list[dict[str, str]]:
    """Per recording, then pooled. Changes are paired by source frame against clean."""
    methods = list(dict.fromkeys(row["method"] for row in rows))
    index = {
        (row["recording"], row["source_frame"], row["condition"], row["method"]): row
        for row in rows
    }
    output: list[dict[str, str]] = []
    for scope in (*recordings, "pooled"):
        members = recordings if scope == "pooled" else (scope,)
        for condition in conditions:
            for method in methods:
                group = [
                    row
                    for row in rows
                    if row["recording"] in members
                    and row["condition"] == condition
                    and row["method"] == method
                ]
                changes: dict[str, list[float]] = {name: [] for name in members}
                selected_changes: list[float] = []
                for row in group:
                    clean = index[(row["recording"], row["source_frame"], CLEAN, method)]
                    changes[row["recording"]].append(
                        float(row["precision"]) - float(clean["precision"])
                    )
                    selected_changes.append(
                        float(row["selected_precision"]) - float(clean["selected_precision"])
                    )
                low, high = _interval(changes)
                posed = [row for row in group if row["pose_returned"] == "yes"]
                output.append(
                    {
                        "scope": scope,
                        "condition": condition,
                        "method": method,
                        "pairs": str(len(group)),
                        "mean_repeatability": _mean(_column(group, "repeatability")),
                        "mean_precision": _mean(_column(group, "precision")),
                        "mean_selected_precision": _mean(_column(group, "selected_precision")),
                        "precision_change": _mean(
                            [value for values in changes.values() for value in values]
                        ),
                        "precision_change_low": low,
                        "precision_change_high": high,
                        "selected_precision_change": _mean(selected_changes),
                        "pose_attempted": str(len(group)),
                        "pose_returned": str(len(posed)),
                        "median_rotation_error_deg": _median(_column(posed, "rotation_error_deg")),
                        "median_translation_error_m": _median(
                            _column(posed, "translation_error_m")
                        ),
                    }
                )
    return output


def _interval(changes: dict[str, list[float]]) -> tuple[str, str]:
    groups = [np.asarray(values, dtype=np.float64) for values in changes.values() if values]
    if not groups or all(len(group) < 2 for group in groups):
        return "", ""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    total = sum(len(group) for group in groups)
    draws = np.zeros(BOOTSTRAP_DRAWS, dtype=np.float64)
    for group in groups:
        picks = rng.integers(0, len(group), size=(BOOTSTRAP_DRAWS, len(group)))
        draws += group[picks].sum(axis=1)
    low, high = np.percentile(draws / total, [2.5, 97.5])
    return f"{float(low):.6f}", f"{float(high):.6f}"


def _column(rows: list[dict[str, str]], name: str) -> list[float]:
    return [float(row[name]) for row in rows]


def _rows(table: Path, recording: str, condition: str) -> list[dict[str, str]]:
    with table.open(newline="") as handle:
        scored = list(csv.DictReader(handle))
    rows: list[dict[str, str]] = []
    for row in scored:
        returned = row["vo_rotation_error_deg"] != ""
        rows.append(
            {
                "recording": recording,
                "source_frame": row["source_frame"],
                "condition": condition,
                "method": row["method"],
                "detected_target": row["detected_b"],
                "repeatability": row["retention"],
                "matches": row["matches"],
                "correct": row["correct"],
                "precision": row["precision"],
                "selected": row["selected"],
                "selected_correct": row["selected_correct"],
                "selected_precision": row["selected_precision"],
                "pose_returned": "yes" if returned else "no",
                "pose_inliers": row["vo_inliers"],
                "rotation_error_deg": row["vo_rotation_error_deg"],
                "translation_error_m": row["vo_translation_error_m"],
            }
        )
    return rows


def _truth(cell: Path) -> list[dict[str, Any]]:
    return json.loads((cell / "simulation_ground_truth.json").read_text())


def _geometry(truth: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in frame.items() if key != "photometric"} for frame in truth]


def _source_frames(batch: Path) -> list[int]:
    return [int(value) for value in json.loads((batch / "sweep.json").read_text())["source_frames"]]


def _image(path: Path, gray: bool = False) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"could not read {path}")
    return image


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mean(values: list[float]) -> str:
    return f"{float(np.mean(values)):.6f}" if values else ""


def _median(values: list[float]) -> str:
    return f"{float(np.median(values)):.6f}" if values else ""


def _write(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
