"""Recompute the combined-motion pairs for one simulated cell.

The cell is the current planar-warp batch: one known camera motion, applied to
evenly spaced real frames. Poses use the same ratio test and PnP entry as the
historical diagnostic. Failed poses stay null.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.method.registry import METHOD_NAMES, match_method
from channels.rgbd.method.selection import select_matches
from channels.rgbd.pose.pnp import estimate_pose
from channels.rgbd.simulation.sequences import scale_intrinsics

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    payload = estimate_cell(args.cell)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.out} pairs={payload['pairCount']}")
    for method in payload["methods"]:
        posed = method["posed"]
        print(
            f"{method['id']}: posed {posed}/{payload['pairCount']}; "
            f"median |rotation| {method['medianAbsRotationDeg']}; "
            f"median |translation| {method['medianAbsTranslationM']}"
        )
    return 0


def estimate_cell(cell: Path) -> dict[str, Any]:
    pairs = _pairs(cell)
    if len(pairs) != 30:
        raise ValueError(f"{cell} has {len(pairs)} pairs; the report cell has 30")
    image = cv2.imread(str(pairs[0]["image_a"]), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"could not read {pairs[0]['image_a']}")
    camera = scale_intrinsics(COLOR, image.shape[:2])
    truth_rotation = _rotation_vector_deg(pairs[0]["r10"])
    truth_translation = np.asarray(pairs[0]["t10"], dtype=np.float64).ravel()
    methods = []
    for name in METHOD_NAMES:
        rotation_rows: list[list[float] | None] = []
        translation_rows: list[list[float] | None] = []
        for pair in pairs:
            gray_a = cv2.imread(str(pair["image_a"]), cv2.IMREAD_GRAYSCALE)
            gray_b = cv2.imread(str(pair["image_b"]), cv2.IMREAD_GRAYSCALE)
            depth = cv2.imread(str(pair["depth_a"]), cv2.IMREAD_UNCHANGED)
            if gray_a is None or gray_b is None or depth is None:
                raise ValueError(f"missing an image for source frame {pair['source_frame']}")
            matched = match_method(name, gray_a, gray_b)
            kept = select_matches(matched["matches"]).ratio_kept
            estimate = estimate_pose(kept, depth, camera)
            if estimate.rotation is None or estimate.translation is None:
                rotation_rows.append(None)
                translation_rows.append(None)
                continue
            rotation_rows.append(_rotation_vector_deg(estimate.rotation).round(6).tolist())
            translation_rows.append(
                np.asarray(estimate.translation, dtype=np.float64).ravel().round(6).tolist()
            )
        methods.append(
            _method_summary(name, rotation_rows, translation_rows, truth_rotation, truth_translation)
        )
    motion = json.loads((cell / "simulation_ground_truth.json").read_text())
    warped = next(frame for frame in motion if frame.get("source") is False)
    return {
        "recording": warped["source_dataset"],
        "pairCount": len(pairs),
        "sourceFrames": [int(pair["source_frame"]) for pair in pairs],
        "motionXyzM": list(warped["motion_xyz"]),
        "motionRpyDeg": list(warped["motion_rpy"]),
        "truth": {
            "rotationDeg": truth_rotation.round(6).tolist(),
            "translationM": truth_translation.round(6).tolist(),
        },
        "coordinateFrame": "source camera; rotation vector degrees; translation meters",
        "methods": methods,
        "provenance": {
            "cell": str(cell),
            "solver": "select_matches ratio 0.8, then estimate_pose",
            "depth": "planar warp millimeters",
        },
    }


def _pairs(cell: Path) -> list[dict[str, Any]]:
    frames = json.loads((cell / "simulation_ground_truth.json").read_text())
    names = {int(path.stem): path.name for path in sorted((cell / "rgb").glob("*.png"))}
    source_index: int | None = None
    pairs: list[dict[str, Any]] = []
    for frame in frames:
        index = int(frame["index"])
        if frame.get("source"):
            source_index = index
            continue
        if source_index is None:
            continue
        pairs.append(
            {
                "source_frame": int(frame["source_frame"]),
                "image_a": cell / "rgb" / names[source_index],
                "image_b": cell / "rgb" / names[index],
                "depth_a": cell / "depth" / names[source_index],
                "r10": np.asarray(frame["r10"], dtype=np.float64).reshape(3, 3),
                "t10": np.asarray(frame["t10"], dtype=np.float64),
            }
        )
    return pairs


def _rotation_vector_deg(rotation: np.ndarray) -> np.ndarray:
    vector, _ = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64))
    return np.degrees(np.asarray(vector, dtype=np.float64).ravel())


def _method_summary(
    name: str,
    rotation_rows: list[list[float] | None],
    translation_rows: list[list[float] | None],
    truth_rotation: np.ndarray,
    truth_translation: np.ndarray,
) -> dict[str, Any]:
    posed = [row for row in rotation_rows if row is not None]
    translations = [row for row in translation_rows if row is not None]
    if posed:
        rotation_gap = np.median(np.abs(np.asarray(posed) - truth_rotation), axis=0)
        translation_gap = np.median(np.abs(np.asarray(translations) - truth_translation), axis=0)
        rotation_summary = [round(float(value), 6) for value in rotation_gap]
        translation_summary = [round(float(value), 6) for value in translation_gap]
    else:
        rotation_summary = None
        translation_summary = None
    return {
        "id": name,
        "posed": len(posed),
        "rotationDeg": rotation_rows,
        "translationM": translation_rows,
        "medianAbsRotationDeg": rotation_summary,
        "medianAbsTranslationM": translation_summary,
    }


if __name__ == "__main__":
    raise SystemExit(main())
