"""Run image-only SfM on one extracted recording and write the raw products.

RGB estimates the poses and the sparse structure. Registered depth at the
first camera supplies one scale afterwards. A GrassVIO world sidecar is not
read here; the caller exports that frame only when the scale and the anchor
both check out.
"""

# Feature caches and OpenCV matches are only partly covered by the stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false
# pyright: reportCallIssue=false

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

from channels.calibration import COLOR
from channels.rgbd.pose.depth_alignment import COLOR_DISTORTION
from channels.sfm.adaptive import densify_gaps
from channels.sfm.camera import (
    filtered_sequence_features,
    normalized_xy,
    reciprocal_indices,
)
from channels.sfm.flow import temporal_filter, track_window
from channels.sfm.keyframes import assess_two_view, stride_indices
from channels.sfm.map import coverage, lift_depth, write_depth_map
from channels.sfm.recording import RecordingView
from channels.sfm.scale import camera_to_world, estimate_scale, sample_depth, scale_points
from channels.sfm.solver import Feature, Track, build_tracks, reconstruct

UPSTREAM_COMMIT = "060ba9e56c0a0b40c3110431a84036e1846895eb"
UPSTREAM_REPOSITORY = "hvsr-uw/grassvio-tools"
UPSTREAM_BRANCH = "multiview-and-inertial-validation"


@dataclass(frozen=True)
class SfmConfig:
    """Sampling used for one reconstruction. The values are part of the cache key."""

    stride: int = 25
    support_frames: int = 25
    adaptive: bool = True
    adaptive_step: int = 5
    max_points: int = 3600
    anchor_frame: int | None = None


@dataclass(frozen=True)
class Reconstruction:
    """Paths and the pose document written under ``internal``."""

    recording: str
    payload: dict[str, Any]
    points: np.ndarray
    track_ids: np.ndarray
    fingerprint: str
    internal: Path
    cached: bool


def reconstruct_recording(
    dataset: Path,
    output: Path,
    config: SfmConfig | None = None,
    *,
    force: bool = False,
) -> Reconstruction:
    """Reconstruct ``dataset`` into ``output/internal`` and return the document."""
    chosen = config or SfmConfig()
    view = RecordingView(dataset)
    fingerprint = source_fingerprint(dataset, chosen, len(view))
    internal = output / "internal"
    cached = None if force else _load_cached(internal, fingerprint)
    if cached is not None:
        print(f"{dataset.name}: cached SfM reconstruction", flush=True)
        return cached
    internal.mkdir(parents=True, exist_ok=True)
    selected = stride_indices(len(view), chosen.stride, chosen.anchor_frame)
    _write_json(
        internal / "schedule.json",
        {
            "recording": dataset.name,
            "schedule": "stride",
            "stride": chosen.stride,
            "support_frames": chosen.support_frames,
            "anchor_frame": chosen.anchor_frame,
            "selected_frames": selected,
            "generated_locally": True,
        },
    )
    coarse = _solve(view, internal, selected, chosen.support_frames, chosen.max_points, "coarse")
    final = coarse
    sampling = "ordinary_stride"
    if chosen.adaptive and coarse["unregistered_frames"]:
        dense_frames = densify_gaps(
            selected, set(coarse["unregistered_frames"]), chosen.adaptive_step
        )
        budget = max(chosen.max_points, 100 * len(dense_frames))
        dense = _solve(view, internal, dense_frames, chosen.adaptive_step, budget, "adaptive")
        dense["payload"]["original_selected_frames"] = selected
        dense["payload"]["original_registered_frames"] = coarse["payload"]["registered_frames"]
        dense["payload"]["coarse_unregistered_frames"] = coarse["unregistered_frames"]
        dense["payload"]["feature_support_window_frames"] = chosen.adaptive_step
        dense["payload"]["sampling"] = (
            "add_five_frame_keyframes_around_unsupported_intervals"
        )
        dense["payload"]["adaptive_is_different_window"] = True
        _write_json(internal / "coarse_reconstruction.json", coarse["payload"])
        final = dense
        sampling = str(dense["payload"]["sampling"])
    payload = final["payload"]
    payload["sampling"] = sampling
    payload["source_fingerprint"] = fingerprint
    payload["upstream_commit"] = UPSTREAM_COMMIT
    payload["upstream_repository"] = UPSTREAM_REPOSITORY
    payload["upstream_branch"] = UPSTREAM_BRANCH
    points = final["points"]
    track_ids = final["track_ids"]
    _write_json(internal / "reconstruction.json", payload)
    np.savez_compressed(internal / "structure.npz", points=points, track_ids=track_ids)
    _write_ply(internal / "structure.ply", points)
    _write_json(internal / "diagnostics.json", final["diagnostics"])
    _write_tracks(internal / "feature_tracks.json", fingerprint, final["tracks"])
    if payload["metric_scale"].get("usable") is True and len(points):
        _write_metric_map(view, internal, payload, points)
    else:
        _write_json(
            internal / "map_status.json",
            {
                "depth_map": "blocked",
                "reason": "metric scale is not usable, so the depth map was not posed in metres",
            },
        )
    print(
        f"{dataset.name}: registered {len(payload['registered_frames'])}/"
        f"{len(payload['selected_frames'])} "
        f"scale={payload['pose_units']}",
        flush=True,
    )
    return Reconstruction(dataset.name, payload, points, track_ids, fingerprint, internal, False)


def source_fingerprint(dataset: Path, config: SfmConfig, frame_count: int) -> str:
    """Hash the recording tables, calibration, and config. Images stay in the extract."""
    digest = hashlib.sha256()
    digest.update(UPSTREAM_COMMIT.encode())
    digest.update(json.dumps(asdict(config), sort_keys=True).encode())
    digest.update(np.asarray(COLOR.matrix(), dtype=np.float64).tobytes())
    digest.update(np.asarray(COLOR_DISTORTION, dtype=np.float64).tobytes())
    digest.update(str(frame_count).encode())
    for name in ("rgb_timestamps.csv", "depth_timestamps.csv", "metadata.json"):
        path = dataset / name
        if path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _solve(
    view: RecordingView,
    internal: Path,
    frame_ids: list[int],
    support_frames: int,
    max_points: int,
    label: str,
) -> dict[str, Any]:
    features = _load_features(view, internal / f"{label}_features.npz", frame_ids, support_frames)
    links = _augment(view, internal / f"{label}_flow.npz", frame_ids, features)
    focal = float((COLOR.fx + COLOR.fy) / 2)
    tracks, edges = build_tracks(features, focal, links)
    poses, points, diagnostics = reconstruct(features, tracks, focal, max_points=max_points)
    depth = view.depth_meters(frame_ids[0]) if frame_ids else None
    scale, scale_info = estimate_scale(points, tracks, features, depth)
    order, matrices = camera_to_world(poses, scale)
    track_ids, cloud = scale_points(points, scale)
    registered = [frame_ids[camera] for camera in order]
    unregistered = [frame for frame in frame_ids if frame not in set(registered)]
    pair_checks = _pair_checks(features, frame_ids)
    heldout = _heldout_depth(view, frame_ids, order, matrices, points, tracks, features, scale)
    payload: dict[str, Any] = {
        "recording": view.dataset.name,
        "selected_frames": frame_ids,
        "registered_frames": registered,
        "unregistered_frames": unregistered,
        "poses_camera_to_world": [pose.tolist() for pose in matrices],
        "timestamps_ns": [view.frame(frame).global_timestamp_ns for frame in registered],
        "pose_units": "metres_from_initial_depth"
        if scale is not None
        else "arbitrary_visual_units",
        "metric_scale": scale_info,
        "diagnostics": diagnostics,
        "feature_tracks": len(tracks),
        "matching_edges": len(edges),
        "feature_support_window_frames": support_frames,
        "landmark_cap": max_points,
        "depth_used_in_pose_or_bundle_fit": False,
        "imu_used_in_reconstruction": False,
        "metric_ground_truth_available": False,
        "synthetic_fixture": False,
        "calibration": {
            "fx": COLOR.fx,
            "fy": COLOR.fy,
            "cx": COLOR.cx,
            "cy": COLOR.cy,
            "model": "Inverse Brown Conrady",
        },
    }
    report = {
        "pair_checks": pair_checks,
        "heldout_depth": heldout,
        "solver": diagnostics,
        "scale": scale_info,
        "support_frames": support_frames,
        "label": label,
    }
    return {
        "payload": payload,
        "points": cloud,
        "track_ids": track_ids,
        "tracks": tracks,
        "diagnostics": report,
        "unregistered_frames": unregistered,
    }


def _load_features(
    view: RecordingView, cache: Path, frame_ids: list[int], support_frames: int
) -> list[Feature]:
    fingerprint = _table_fingerprint(view, frame_ids, support_frames, "features")
    loaded = _read_feature_cache(cache, fingerprint, len(frame_ids))
    if loaded is not None:
        return loaded
    features: list[Feature] = []
    arrays: dict[str, np.ndarray] = {"fingerprint": np.array(fingerprint)}
    for position, frame in enumerate(frame_ids):
        window = view.support_indices(frame, support_frames)
        grays = [view.gray(index) for index in window]
        pixels, descriptors = filtered_sequence_features(grays)
        features.append({"pixels": pixels, "xy": normalized_xy(pixels), "descriptors": descriptors})
        arrays[f"p{position}"] = pixels
        arrays[f"x{position}"] = features[-1]["xy"]
        arrays[f"d{position}"] = descriptors
        print(f"temporal features {position + 1}/{len(frame_ids)}: {len(pixels)}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)
    return features


def _augment(
    view: RecordingView,
    cache: Path,
    frame_ids: list[int],
    features: list[Feature],
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    fingerprint = _table_fingerprint(view, frame_ids, len(features), "flow")
    for feature in features:
        fingerprint = hashlib.sha256(fingerprint.encode() + feature["pixels"].tobytes()).hexdigest()
    if cache.is_file():
        with np.load(cache) as saved:
            if str(saved["fingerprint"]) == fingerprint:
                for position, feature in enumerate(features):
                    feature["pixels"] = saved[f"p{position}"]
                    feature["xy"] = normalized_xy(feature["pixels"])
                return [
                    (position, position + 1, saved[f"s{position}"], saved[f"t{position}"])
                    for position in range(len(frame_ids) - 1)
                ]
    original_counts = [len(feature["pixels"]) for feature in features]
    links: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    arrays: dict[str, np.ndarray] = {"fingerprint": np.array(fingerprint)}
    for position in range(len(frame_ids) - 1):
        pixels = features[position]["pixels"]
        carried = np.arange(original_counts[position], len(pixels))[:2500]
        fresh = np.arange(original_counts[position])
        if len(carried) and len(fresh):
            distances = cv2.BFMatcher().match(
                np.float32(pixels[fresh]), np.float32(pixels[carried])
            )
            fresh = fresh[np.array([match.distance > 4.0 for match in distances])]
        selected = np.r_[carried, fresh[:1500]]
        grays = [
            view.gray(frame) for frame in range(frame_ids[position], frame_ids[position + 1] + 1)
        ]
        history, _detected, identities = track_window(
            grays, initial_points=np.float32(pixels[selected]), return_ids=True
        )
        keep, _scores = temporal_filter(history, residual_threshold_px=1.5)
        source = selected[identities[keep]]
        endpoints = history[-1][keep]
        offset = len(features[position + 1]["pixels"])
        target = np.arange(offset, offset + len(endpoints))
        if len(endpoints):
            features[position + 1]["pixels"] = np.vstack(
                (features[position + 1]["pixels"], endpoints)
            )
        features[position + 1]["xy"] = normalized_xy(features[position + 1]["pixels"])
        links.append((position, position + 1, source, target))
        arrays[f"s{position}"] = source
        arrays[f"t{position}"] = target
        print(f"carried temporal sites {position}->{position + 1}: {len(endpoints)}", flush=True)
    for position, feature in enumerate(features):
        arrays[f"p{position}"] = feature["pixels"]
    np.savez_compressed(cache, **arrays)
    return links


def _pair_checks(features: list[Feature], frame_ids: list[int]) -> list[dict[str, Any]]:
    matrix = COLOR.matrix()
    records: list[dict[str, Any]] = []
    for position in range(len(features) - 1):
        matches = reciprocal_indices(
            features[position]["descriptors"], features[position + 1]["descriptors"]
        )
        record: dict[str, Any] = {
            "source_frame": frame_ids[position],
            "target_frame": frame_ids[position + 1],
            "matches": len(matches),
            "eligible": False,
            "reason": "too_few_matches",
            "translation_scale": "unknown",
        }
        if len(matches) >= 20:
            paired = np.array(matches)
            assessed = assess_two_view(
                features[position]["pixels"][paired[:, 0]],
                features[position + 1]["pixels"][paired[:, 1]],
                matrix,
            )
            assessed.pop("plane_homography", None)
            assessed.pop("R_source_to_target", None)
            record = assessed
            record["source_frame"] = frame_ids[position]
            record["target_frame"] = frame_ids[position + 1]
        records.append(record)
    return records


def _heldout_depth(
    view: RecordingView,
    frame_ids: list[int],
    order: list[int],
    matrices: list[np.ndarray],
    points: dict[int, np.ndarray],
    tracks: list[Track],
    features: list[Feature],
    scale: float | None,
) -> dict[str, Any]:
    """Compare later measured depth with scaled landmarks. This does not refit poses."""
    if scale is None:
        return {
            "status": "blocked_without_metric_scale",
            "used_in_pose_or_bundle_fit": False,
        }
    pose_of = {camera: pose for camera, pose in zip(order, matrices, strict=True)}
    residuals: list[float] = []
    for camera, frame in enumerate(frame_ids):
        if camera == 0 or camera not in pose_of:
            continue
        depth = view.depth_meters(frame)
        if depth is None:
            continue
        world_to_camera = np.linalg.inv(pose_of[camera])
        for track_id, point in points.items():
            if camera not in tracks[track_id]:
                continue
            observed = world_to_camera[:3, :3] @ (point * scale) + world_to_camera[:3, 3]
            if observed[2] <= 0.05:
                continue
            pixel = features[camera]["pixels"][tracks[track_id][camera]]
            measured = sample_depth(depth, pixel.reshape(1, 2))[0]
            if np.isfinite(measured):
                residuals.append(float(measured - observed[2]))
    if len(residuals) < 30:
        return {
            "status": "insufficient_heldout_depth",
            "points": len(residuals),
            "used_in_pose_or_bundle_fit": False,
        }
    values = np.array(residuals)
    return {
        "status": "compared",
        "points": int(len(values)),
        "median_z_residual_m": float(np.median(values)),
        "median_absolute_z_residual_m": float(np.median(np.abs(values))),
        "used_in_pose_or_bundle_fit": False,
    }


def _write_metric_map(
    view: RecordingView, internal: Path, payload: dict[str, Any], structure: np.ndarray
) -> None:
    del structure
    frames = payload["registered_frames"]
    poses = payload["poses_camera_to_world"]
    clouds: list[np.ndarray] = []
    frames_used: list[dict[str, Any]] = []
    for frame, pose in zip(frames, poses, strict=False):
        depth = view.depth_meters(int(frame))
        if depth is None:
            frames_used.append({"frame": int(frame), "status": "no_paired_depth"})
            continue
        lifted = lift_depth(depth, np.asarray(pose, float))
        clouds.append(lifted)
        frames_used.append({"frame": int(frame), "status": "lifted", **coverage(depth)})
    points = np.vstack(clouds) if clouds else np.empty((0, 3))
    np.savez_compressed(internal / "depth_samples.npz", points=points)
    note = "image_only_multiview_SfM_initial_depth_scale; holes are pixels without registered depth"
    if len(points) == 0:
        _write_json(
            internal / "map_status.json",
            {
                "depth_map": "blocked",
                "reason": "no registered depth could be lifted",
                "frames": frames_used,
            },
        )
        return
    summary = write_depth_map(
        points,
        internal / "map",
        frame_name="sfm_camera0",
        note=note,
    )
    summary["frames"] = frames_used
    summary["camera_pose_source"] = "image_only_multiview_SfM_initial_depth_scale"
    _write_json(internal / "map" / "registered_map.json", summary)


def _load_cached(internal: Path, fingerprint: str) -> Reconstruction | None:
    path = internal / "reconstruction.json"
    structure = internal / "structure.npz"
    if not path.is_file() or not structure.is_file():
        return None
    payload = cast(dict[str, Any], json.loads(path.read_text()))
    if payload.get("source_fingerprint") != fingerprint:
        return None
    with np.load(structure) as saved:
        points = np.array(saved["points"])
        track_ids = np.array(saved["track_ids"])
    return Reconstruction(
        str(payload.get("recording", "")), payload, points, track_ids, fingerprint, internal, True
    )


def _table_fingerprint(view: RecordingView, frame_ids: list[int], support: int, label: str) -> str:
    digest = hashlib.sha256()
    digest.update(label.encode())
    digest.update(UPSTREAM_COMMIT.encode())
    digest.update(json.dumps(frame_ids).encode())
    digest.update(str(support).encode())
    digest.update(str(len(view)).encode())
    return digest.hexdigest()


def _read_feature_cache(cache: Path, fingerprint: str, count: int) -> list[Feature] | None:
    if not cache.is_file():
        return None
    with np.load(cache) as saved:
        if str(saved["fingerprint"]) != fingerprint:
            return None
        return [
            {"pixels": saved[f"p{i}"], "xy": saved[f"x{i}"], "descriptors": saved[f"d{i}"]}
            for i in range(count)
        ]


def _write_tracks(path: Path, fingerprint: str, tracks: list[Track]) -> None:
    encoded = [{str(camera): int(key) for camera, key in track.items()} for track in tracks]
    _write_json(path, {"fingerprint": fingerprint, "tracks": encoded})


def _write_ply(path: Path, points: np.ndarray) -> None:
    finite = points[np.isfinite(points).all(axis=1)] if len(points) else points
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(finite)}",
        "property float x",
        "property float y",
        "property float z",
        "end_header",
    ]
    lines.extend(f"{point[0]:.8g} {point[1]:.8g} {point[2]:.8g}" for point in finite)
    path.write_text("\n".join(lines) + "\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2, allow_nan=False) + "\n")


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value
