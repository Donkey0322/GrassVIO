"""Convert rejected GrassVIO SIFT matches into a filtered OpenVINS dataset."""

# OpenCV arrays and MatchPair dictionaries have partially unknown stubs.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.openvins.io import OpenVinsDataError, timestamp_text
from channels.rgbd.method.registry import match_method
from channels.rgbd.method.selection import select_matches
from channels.rgbd.method.types import MatchPair
from channels.rgbd.pose.depth_alignment import align_depth_to_color
from channels.rgbd.reliability.matches import (
    RELIABILITY_MODES,
    filter_scored_matches,
    score_match_pairs,
)
from channels.rgbd.trajectory.odometry import (
    color_motion,
    load_recording_imu,
    pair_depth,
)
from extract.frames import Frame, read_frames
from extract.repo import repo_root

VisualMaskMode = Literal["residual", "spatial"]


@dataclass(frozen=True)
class VisualMaskSummary:
    output_dataset: Path
    masks: Path
    images: int
    pairs: int
    candidates: int
    scorable: int
    rejected: int
    masked_pixels: int


@dataclass(frozen=True)
class PairMaskSummary:
    source_frame: int
    target_frame: int
    candidates: int
    scorable: int
    kept: int
    rejected: int


def build_visual_filter_dataset(
    extract: Path,
    base_dataset: Path,
    output_dataset: Path,
    *,
    mode: VisualMaskMode = "spatial",
    keep_fraction: float = 0.9,
    radius_px: int = 20,
) -> VisualMaskSummary:
    """Write an OpenVINS dataset whose rejected SIFT regions are featureless."""
    if mode not in ("residual", "spatial") or mode not in RELIABILITY_MODES:
        raise OpenVinsDataError(f"unsupported visual mask mode: {mode}")
    if not 0.0 <= keep_fraction <= 1.0:
        raise OpenVinsDataError("keep_fraction must be in [0, 1]")
    if radius_px <= 0:
        raise OpenVinsDataError("radius_px must be positive")
    extract = extract.resolve()
    base_dataset = base_dataset.resolve()
    output_dataset = output_dataset.resolve()
    if not (base_dataset / "imu.csv").is_file():
        raise OpenVinsDataError(f"missing OpenVINS IMU table in {base_dataset}")
    if not (base_dataset / "config" / "estimator_config.yaml").is_file():
        raise OpenVinsDataError(f"missing OpenVINS config in {base_dataset}")
    frames = read_frames(extract / "rgb_timestamps.csv")
    depth_frames = read_frames(extract / "depth_timestamps.csv")
    source_dims = _image_shape(extract, frames[0])
    height, width = source_dims
    masks = [_keep_mask(height, width) for _ in frames]
    depth_of = pair_depth(frames, depth_frames, max_gap_ns=40_000_000)
    imu = load_recording_imu(extract)
    if imu is None:
        raise OpenVinsDataError(f"missing IMU CSV files in {extract}")
    camera_matrix = COLOR.matrix()
    pair_rows: list[PairMaskSummary] = []
    total_candidates = 0
    total_scorable = 0
    total_rejected = 0
    for source, target in zip(frames[:-1], frames[1:], strict=True):
        partner = depth_of.get(source.index)
        if partner is None:
            pair_rows.append(PairMaskSummary(source.index, target.index, 0, 0, 0, 0))
            continue
        gray_source = _read_gray(extract / "rgb" / source.filename)
        gray_target = _read_gray(extract / "rgb" / target.filename)
        depth_mm = _read_depth(extract / "depth" / partner.frame.filename)
        if gray_source is None or gray_target is None or depth_mm is None:
            pair_rows.append(PairMaskSummary(source.index, target.index, 0, 0, 0, 0))
            continue
        motion = color_motion(
            imu[0],
            imu[1],
            source.global_timestamp_ns,
            target.global_timestamp_ns,
        )
        if motion is None:
            pair_rows.append(PairMaskSummary(source.index, target.index, 0, 0, 0, 0))
            continue
        matched = match_method("sift", gray_source, gray_target)
        candidates = select_matches(matched["matches"]).ratio_kept
        scores = score_match_pairs(
            candidates,
            align_depth_to_color(depth_mm),
            motion,
            camera_matrix,
        )
        decision = filter_scored_matches(
            candidates,
            scores,
            mode,
            keep_fraction=keep_fraction,
        )
        kept_keys = {_match_key(pair) for pair in decision.kept}
        rejected = [
            pair
            for pair, score in zip(candidates, scores, strict=True)
            if score.scorable and _match_key(pair) not in kept_keys
        ]
        source_mask = masks[source.index]
        target_mask = masks[target.index]
        for pair in rejected:
            cv2.circle(
                source_mask,
                (round(pair["x_a"]), round(pair["y_a"])),
                radius_px,
                0,
                -1,
            )
            cv2.circle(
                target_mask,
                (round(pair["x_b"]), round(pair["y_b"])),
                radius_px,
                0,
                -1,
            )
        row = PairMaskSummary(
            source.index,
            target.index,
            decision.candidates,
            decision.scorable,
            decision.kept_scored,
            decision.excluded,
        )
        pair_rows.append(row)
        total_candidates += row.candidates
        total_scorable += row.scorable
        total_rejected += row.rejected
    output_dataset.mkdir(parents=True, exist_ok=True)
    rgb_dir = output_dataset / "rgb"
    mask_dir = output_dataset / "masks"
    rgb_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    image_rows: list[tuple[int, int, str]] = []
    time_origin = _time_origin(base_dataset)
    masked_pixels = 0
    repo = repo_root()
    for frame, mask in zip(frames, masks, strict=True):
        image = cv2.imread(str(extract / "rgb" / frame.filename), cv2.IMREAD_COLOR)
        if image is None:
            raise OpenVinsDataError(f"could not read RGB image {frame.filename}")
        masked = np.asarray(image, dtype=np.uint8).copy()
        rejected = mask == 0
        masked[rejected] = 0
        masked_pixels += int(np.count_nonzero(rejected))
        image_path = rgb_dir / frame.filename
        mask_path = mask_dir / frame.filename
        if not cv2.imwrite(str(image_path), masked):
            raise OpenVinsDataError(f"could not write {image_path}")
        if not cv2.imwrite(str(mask_path), mask):
            raise OpenVinsDataError(f"could not write {mask_path}")
        image_rows.append(
            (
                frame.global_timestamp_ns - time_origin,
                frame.global_timestamp_ns,
                image_path.relative_to(repo).as_posix(),
            )
        )
    shutil.copy2(base_dataset / "imu.csv", output_dataset / "imu.csv")
    shutil.copytree(
        base_dataset / "config",
        output_dataset / "config",
        dirs_exist_ok=True,
    )
    _write_images_csv(output_dataset / "images.csv", image_rows, frames)
    _write_pair_csv(output_dataset / "visual_filter_pairs.csv", pair_rows)
    _write_manifest(
        base_dataset,
        output_dataset,
        mode,
        keep_fraction,
        radius_px,
        total_candidates,
        total_scorable,
        total_rejected,
        masked_pixels,
    )
    return VisualMaskSummary(
        output_dataset,
        mask_dir,
        len(frames),
        len(pair_rows),
        total_candidates,
        total_scorable,
        total_rejected,
        masked_pixels,
    )


def _match_key(pair: MatchPair) -> tuple[int, int]:
    return pair["index_a"], pair["index_b"]


def _image_shape(extract: Path, frame: Frame) -> tuple[int, int]:
    image = cv2.imread(str(extract / "rgb" / frame.filename), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OpenVinsDataError(f"could not read RGB image {frame.filename}")
    return int(image.shape[0]), int(image.shape[1])


def _keep_mask(height: int, width: int) -> np.ndarray:
    return np.full((height, width), 255, dtype=np.uint8)


def _read_gray(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if image is None else np.asarray(image)


def _read_depth(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return None if image is None else np.asarray(image)


def _time_origin(base_dataset: Path) -> int:
    path = base_dataset / "manifest.json"
    parsed: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise OpenVinsDataError(f"invalid manifest root: {path}")
    origin = cast("dict[str, object]", parsed).get("time_origin_ns")
    if not isinstance(origin, int):
        raise OpenVinsDataError(f"manifest has no time_origin_ns: {path}")
    return origin


def _write_images_csv(
    path: Path,
    rows: Sequence[tuple[int, int, str]],
    frames: Sequence[Frame],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("timestamp", "timestamp_ns", "path", "source_index"))
        for (relative_ns, timestamp_ns, image_path), frame in zip(rows, frames, strict=True):
            del timestamp_ns
            writer.writerow(
                (
                    timestamp_text(relative_ns),
                    relative_ns,
                    image_path,
                    frame.index,
                )
            )


def _write_pair_csv(path: Path, rows: Sequence[PairMaskSummary]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "source_frame",
                "target_frame",
                "candidates",
                "scorable",
                "kept",
                "rejected",
            )
        )
        for row in rows:
            writer.writerow(
                (
                    row.source_frame,
                    row.target_frame,
                    row.candidates,
                    row.scorable,
                    row.kept,
                    row.rejected,
                )
            )


def _write_manifest(
    base_dataset: Path,
    output_dataset: Path,
    mode: str,
    keep_fraction: float,
    radius_px: int,
    candidates: int,
    scorable: int,
    rejected: int,
    masked_pixels: int,
) -> None:
    source = json.loads((base_dataset / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise OpenVinsDataError("base OpenVINS manifest is not an object")
    manifest = dict(cast("dict[str, object]", source))
    manifest["source_openvins_dataset"] = str(base_dataset)
    manifest["visual_filter"] = {
        "frontend": "GrassVIO SIFT",
        "mode": mode,
        "keep_fraction": keep_fraction,
        "mask_radius_px": radius_px,
        "candidates": candidates,
        "scorable": scorable,
        "rejected": rejected,
        "masked_pixels": masked_pixels,
        "note": (
            "Rejected matches black out a circular neighborhood in the RGB frames. "
            "OpenVINS therefore runs its normal KLT tracker on the filtered images."
        ),
    }
    (output_dataset / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
