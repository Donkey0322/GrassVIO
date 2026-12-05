"""Incremental triangulation, PnP, and robust bundle adjustment.

Ported from ``hvsr-uw/grassvio-tools`` ``stitch-map/multiview_sfm.py`` at
``060ba9e56c0a0b40c3110431a84036e1846895eb``. Depth and IMU do not enter this fit.
The first camera and one seed translation component fix the gauge.
"""

# Solver arrays and SciPy results are only partly covered by the stubs.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false
# pyright: reportCallIssue=false, reportUnnecessaryComparison=false
# pyright: reportUnknownLambdaType=false

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from channels.sfm.camera import reciprocal_indices
from channels.sfm.keyframes import assess_two_view

Feature = dict[str, np.ndarray]
Track = dict[int, int]


class TrackUnion:
    """Reject a union that would put two features of one camera on one landmark."""

    def __init__(self) -> None:
        self.parent: dict[tuple[int, int], tuple[int, int]] = {}
        self.members: dict[tuple[int, int], dict[int, int]] = {}

    def find(self, key: tuple[int, int]) -> tuple[int, int]:
        if key not in self.parent:
            self.parent[key] = key
            self.members[key] = {key[0]: key[1]}
        if self.parent[key] != key:
            self.parent[key] = self.find(self.parent[key])
        return self.parent[key]

    def merge(self, left: tuple[int, int], right: tuple[int, int]) -> bool:
        left, right = self.find(left), self.find(right)
        if left == right:
            return True
        if self.members[left].keys() & self.members[right].keys():
            return False
        if len(self.members[left]) < len(self.members[right]):
            left, right = right, left
        self.parent[right] = left
        self.members[left].update(self.members.pop(right))
        return True


def build_tracks(
    features: list[Feature],
    focal: float,
    flow_links: list[tuple[int, int, np.ndarray, np.ndarray]] | None = None,
) -> tuple[list[Track], list[dict[str, int]]]:
    """Join temporal links and reciprocal essential-matrix matches into tracks."""
    union = TrackUnion()
    for source_camera, target_camera, source, target in flow_links or []:
        for left, right in zip(source, target, strict=False):
            union.merge((source_camera, int(left)), (target_camera, int(right)))
    edges: list[dict[str, int]] = []
    for left in range(len(features)):
        for right in range(left + 1, len(features)):
            matches = reciprocal_indices(
                features[left]["descriptors"], features[right]["descriptors"]
            )
            if len(matches) < 30:
                continue
            paired = np.array(matches)
            source_xy = features[left]["xy"][paired[:, 0]]
            target_xy = features[right]["xy"][paired[:, 1]]
            cv2.setRNGSeed(0)
            _essential, mask = cv2.findEssentialMat(
                source_xy,
                target_xy,
                np.eye(3),
                method=cv2.RANSAC,
                prob=0.999,
                threshold=1.5 / focal,
            )
            if mask is None or int(mask.sum()) < 30:
                continue
            accepted = 0
            for source_index, target_index in paired[mask.ravel() != 0]:
                accepted += union.merge((left, int(source_index)), (right, int(target_index)))
            edges.append({"a": left, "b": right, "matches": len(matches), "admitted": accepted})
        print(f"feature matching {left + 1}/{len(features)}", flush=True)
    tracks = [observations for observations in union.members.values() if len(observations) >= 2]
    tracks.sort(key=lambda track: (-len(track), tuple(sorted(track.items()))))
    return tracks, edges


def triangulate(
    track: Track,
    features: list[Feature],
    poses: dict[int, np.ndarray],
    focal: float,
    min_angle_deg: float = 1.5,
) -> np.ndarray | None:
    """Triangulate one track from its widest registered baseline, or reject it."""
    views = [(camera, key) for camera, key in sorted(track.items()) if camera in poses]
    if len(views) < 2:
        return None
    directions = []
    for camera, key in views:
        ray = poses[camera][:3, :3].T @ np.r_[features[camera]["xy"][key], 1.0]
        directions.append(ray / np.linalg.norm(ray))
    direction = np.array(directions)
    separation = np.degrees(np.arccos(np.clip(direction @ direction.T, -1, 1)))
    first, second = np.unravel_index(int(np.argmax(separation)), separation.shape)
    if separation[first, second] < min_angle_deg:
        return None
    left, left_key = views[int(first)]
    right, right_key = views[int(second)]
    homogeneous = cv2.triangulatePoints(
        poses[left][:3],
        poses[right][:3],
        features[left]["xy"][left_key].reshape(2, 1),
        features[right]["xy"][right_key].reshape(2, 1),
    )[:, 0]
    if abs(homogeneous[3]) < 1e-10:
        return None
    point = homogeneous[:3] / homogeneous[3]
    errors: list[float] = []
    for camera, key in views:
        projected = poses[camera][:3, :3] @ point + poses[camera][:3, 3]
        if projected[2] <= 0.01:
            return None
        errors.append(
            float(
                np.linalg.norm(projected[:2] / projected[2] - features[camera]["xy"][key]) * focal
            )
        )
    if np.median(errors) < 2.5 and max(errors) < 8.0:
        return point
    return None


def bundle_adjust(
    poses: dict[int, np.ndarray],
    points: dict[int, np.ndarray],
    tracks: list[Track],
    features: list[Feature],
    seed: int,
    focal: float,
    max_nfev: int = 60,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[str, Any]]:
    """Refine poses and points. Camera 0 and one seed translation stay fixed."""
    if not points:
        return poses, points, {"status": "no_points"}
    cameras = sorted(poses)
    landmarks = sorted(points)
    camera_id = {camera: index for index, camera in enumerate(cameras)}
    params = np.array(
        [
            np.r_[cv2.Rodrigues(poses[camera][:3, :3])[0].ravel(), poses[camera][:3, 3]]
            for camera in cameras
        ]
    )
    observations: list[np.ndarray] = []
    camera_index: list[int] = []
    point_index: list[int] = []
    for landmark_index, track_id in enumerate(landmarks):
        for camera, key in tracks[track_id].items():
            if camera in poses:
                observations.append(features[camera]["xy"][key])
                camera_index.append(camera_id[camera])
                point_index.append(landmark_index)
    cameras_i = np.array(camera_index)
    points_i = np.array(point_index)
    observed = np.asarray(observations)
    original = np.r_[params.ravel(), np.array([points[track] for track in landmarks]).ravel()]
    free = np.ones(len(original), bool)
    free[:6] = False
    seed_row = camera_id[seed]
    free[seed_row * 6 + 3 + int(np.argmax(np.abs(params[seed_row, 3:])))] = False
    sparsity = lil_matrix((len(observed) * 2, len(original)), dtype=int)
    rows = np.arange(len(cameras_i))
    for column in range(6):
        sparsity[2 * rows, cameras_i * 6 + column] = 1
        sparsity[2 * rows + 1, cameras_i * 6 + column] = 1
    for column in range(3):
        sparsity[2 * rows, len(params) * 6 + points_i * 3 + column] = 1
        sparsity[2 * rows + 1, len(params) * 6 + points_i * 3 + column] = 1

    def residual(value: np.ndarray) -> np.ndarray:
        packed = original.copy()
        packed[free] = value
        camera = packed[: len(params) * 6].reshape(-1, 6)
        xyz = packed[len(params) * 6 :].reshape(-1, 3)
        projected = (
            Rotation.from_rotvec(camera[cameras_i, :3]).apply(xyz[points_i]) + camera[cameras_i, 3:]
        )
        depth = np.maximum(projected[:, 2:], 0.001)
        return ((projected[:, :2] / depth - observed) * focal).ravel()

    before = residual(original[free])
    solved = least_squares(
        residual,
        original[free],
        jac_sparsity=sparsity.tocsr()[:, free],
        loss="soft_l1",
        f_scale=1.0,
        x_scale="jac",
        ftol=1e-5,
        max_nfev=max_nfev,
    )
    after = residual(solved.x)
    packed = original.copy()
    packed[free] = solved.x
    camera_rows = packed[: len(params) * 6].reshape(-1, 6)
    refined: dict[int, np.ndarray] = {}
    for camera, row in zip(cameras, camera_rows, strict=True):
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(row[:3])[0]
        pose[:3, 3] = row[3:]
        refined[camera] = pose
    refined_points = dict(zip(landmarks, packed[len(params) * 6 :].reshape(-1, 3), strict=True))
    return (
        refined,
        refined_points,
        {
            "status": str(solved.message),
            "converged": bool(solved.success),
            "function_evaluations": int(solved.nfev),
            "observations": len(observed),
            "before_median_px": float(np.median(np.linalg.norm(before.reshape(-1, 2), axis=1))),
            "after_median_px": float(np.median(np.linalg.norm(after.reshape(-1, 2), axis=1))),
        },
    )


def reconstruct(
    features: list[Feature],
    tracks: list[Track],
    focal: float,
    max_points: int = 3600,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[str, Any]]:
    """Grow a reconstruction from the strongest two-view seed, then reserve tracks."""
    train = [index for index in range(len(tracks)) if index % 5 != 0]
    seed_candidates: list[tuple[float, int, dict[str, Any]]] = []
    calibration = np.diag([focal, focal, 1.0])
    for camera in range(1, len(features)):
        shared = [index for index in train if 0 in tracks[index] and camera in tracks[index]]
        if len(shared) < 40:
            continue
        source = np.array([features[0]["xy"][tracks[index][0]] for index in shared]) * focal
        target = (
            np.array([features[camera]["xy"][tracks[index][camera]] for index in shared]) * focal
        )
        cv2.setRNGSeed(0)
        checked = assess_two_view(source, target, calibration, min_parallax_deg=2.0)
        if checked["eligible"]:
            score = checked["cheirality_points"] * min(checked["median_parallax_deg"], 10.0)
            seed_candidates.append((float(score), camera, checked))
    if not seed_candidates:
        return {}, {}, {"status": "no_supported_initial_baseline"}
    _score, seed, checked = max(seed_candidates, key=lambda item: item[0])
    seed_pose = np.eye(4)
    seed_pose[:3, :3] = np.asarray(checked["R_source_to_target"], float)
    seed_pose[:3, 3] = np.asarray(checked["t_unit_source_to_target"], float)
    poses = {0: np.eye(4), seed: seed_pose}
    points: dict[int, np.ndarray] = {}
    adjustments: list[dict[str, Any]] = []
    for _pass in range(len(features)):
        budget = min(max_points, max(300, 90 * len(poses)))
        coverage = {
            camera: sum(camera in tracks[track] for track in points)
            for camera in range(len(features))
            if camera not in poses
        }
        priority = sorted(
            (track for track in train if track not in points),
            key=lambda track: (
                -sum(1.0 / (1 + coverage[camera]) for camera in tracks[track] if camera in coverage)
            ),
        )
        for track in priority:
            if len(points) >= budget:
                break
            point = triangulate(tracks[track], features, poses, focal)
            if point is not None:
                points[track] = point
        candidates: list[tuple[int, int, list[int]]] = []
        for camera in range(len(features)):
            if camera not in poses:
                known = [track for track in points if camera in tracks[track]]
                candidates.append((len(known), camera, known))
        added = False
        for count, camera, known in sorted(candidates, reverse=True):
            if count < 30:
                break
            xyz = np.array([points[track] for track in known])
            xy = np.array([features[camera]["xy"][tracks[track][camera]] for track in known])
            cv2.setRNGSeed(0)
            ok, rotation_vec, translation, inliers = cv2.solvePnPRansac(
                xyz,
                xy,
                np.eye(3),
                None,
                iterationsCount=1000,
                reprojectionError=2.5 / focal,
                confidence=0.999,
                flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok or inliers is None or len(inliers) < max(25, 0.4 * count):
                continue
            good = inliers.ravel()
            ok, rotation_vec, translation = cv2.solvePnP(
                xyz[good], xy[good], np.eye(3), None, rotation_vec, translation, True
            )
            if not ok:
                continue
            pose = np.eye(4)
            pose[:3, :3] = cv2.Rodrigues(rotation_vec)[0]
            pose[:3, 3] = translation.ravel()
            positive = (xyz[good] @ pose[:3, :3].T + pose[:3, 3])[:, 2] > 0
            if float(np.mean(positive)) < 0.98:
                continue
            poses[camera] = pose
            print(
                f"SfM registered {camera}: {len(poses)}/{len(features)} cameras, "
                f"{len(points)} points",
                flush=True,
            )
            added = True
            break
        if len(poses) % 5 == 0 or not added:
            poses, points, info = bundle_adjust(poses, points, tracks, features, seed, focal)
            adjustments.append(info)
            points = {
                track: point
                for track, point in points.items()
                if triangulate(tracks[track], features, poses, focal) is not None
            }
            print("bundle adjustment", info["status"], info.get("after_median_px"), flush=True)
        if not added:
            break
    poses, points, info = bundle_adjust(poses, points, tracks, features, seed, focal, max_nfev=100)
    adjustments.append(info)
    holdout_errors: list[float] = []
    holdout_points = 0
    for track_id in range(0, len(tracks), 5):
        visible = {
            camera: key for camera, key in sorted(tracks[track_id].items()) if camera in poses
        }
        if len(visible) < 3:
            continue
        ordered = list(visible.items())
        point = None
        split = 1
        for split in range(1, len(ordered) - 1):
            point = triangulate(
                dict(ordered[:1] + ordered[split : split + 1]), features, poses, focal
            )
            if point is not None:
                break
        if point is None:
            continue
        holdout_points += 1
        for camera, key in ordered[split + 1 :]:
            projected = poses[camera][:3, :3] @ point + poses[camera][:3, 3]
            if projected[2] > 0.01:
                error = float(
                    np.linalg.norm(projected[:2] / projected[2] - features[camera]["xy"][key])
                    * focal
                )
            else:
                error = 1e6
            holdout_errors.append(error)
    return (
        poses,
        points,
        {
            "status": "reconstructed",
            "seed_camera": seed,
            "seed_geometry": _public_seed(checked),
            "bundle_adjustments": adjustments,
            "training_landmarks": len(points),
            "validation_landmarks": holdout_points,
            "validation_observations": len(holdout_errors),
            "validation_median_px": float(np.median(holdout_errors)) if holdout_errors else None,
            "validation_p90_px": float(np.percentile(holdout_errors, 90))
            if holdout_errors
            else None,
            "validation_definition": (
                "excluded from seed fit, PnP and BA; first view and earliest adequate "
                "baseline triangulate, later views score"
            ),
        },
    )


def _public_seed(checked: dict[str, Any]) -> dict[str, Any]:
    return {
        "reason": checked.get("reason"),
        "eligible": checked.get("eligible"),
        "median_parallax_deg": checked.get("median_parallax_deg"),
        "plane_check": checked.get("plane_check"),
        "translation_scale": "unknown",
    }
