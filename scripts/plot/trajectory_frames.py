"""Shared rigid trajectory transforms and numerical checks for saved plot inputs."""

# NumPy stubs expose partially unknown linear algebra types.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

XYZ = ("x", "y", "z")
WORLD_COLUMNS = tuple(f"world_{axis}_m" for axis in XYZ)


def require_world_output(
    parser: ArgumentParser,
    args: Namespace,
    argv: Sequence[str] | None = None,
) -> None:
    """Keep an explicit world redraw out of the command's default output directory."""
    supplied = list(sys.argv[1:] if argv is None else argv)
    listing = "--list" in supplied or bool(getattr(args, "list", False))
    if args.out is None and "--frame" in supplied and args.frame != "legacy" and not listing:
        parser.error(f"--frame {args.frame} requires an explicit --out")


def consecutive_chunks(frames: np.ndarray, mask: np.ndarray | None = None) -> list[np.ndarray]:
    """Return index groups joined only across consecutive, selected frames."""
    selected = np.arange(len(frames)) if mask is None else np.flatnonzero(mask)
    if not len(selected):
        return []
    breaks = (np.diff(selected) != 1) | (np.diff(frames[selected]) != 1)
    return np.split(selected, np.flatnonzero(breaks) + 1)


@dataclass(frozen=True)
class RigidTransform:
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        r, t = self.rotation, self.translation
        if (
            r.shape != (3, 3)
            or t.shape != (3,)
            or not np.all(np.isfinite(t))
            or not np.allclose(r @ r.T, np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(r), 1.0, atol=1e-8)
        ):
            raise ValueError("expected a finite right-handed rigid transform")

    def apply(self, points: np.ndarray) -> np.ndarray:
        return points @ self.rotation.T + self.translation

    def inverse(self) -> RigidTransform:
        return RigidTransform(self.rotation.T, -self.rotation.T @ self.translation)

    def metadata(self) -> dict[str, object]:
        return {"rotation": self.rotation.tolist(), "translation_m": self.translation.tolist()}


def invariants(
    before: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    after: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    *,
    atol: float = 1e-8,
) -> dict[str, object]:
    """Check support and 3D norms, including errors on the original matched support."""
    if before.keys() != after.keys():
        raise ValueError("trajectory conversion changed the set of series")
    series: dict[str, object] = {}
    errors: dict[str, object] = {}
    for name, points in before.items():
        keys = sorted(points)
        if not keys or points.keys() != after[name].keys():
            raise ValueError(f"{name} has empty or changed frame/timestamp support")
        old = np.vstack([points[key] for key in keys])
        new = np.vstack([after[name][key] for key in keys])
        steps = np.linalg.norm(np.diff(old, axis=0), axis=1)
        new_steps = np.linalg.norm(np.diff(new, axis=0), axis=1)
        old_endpoint = float(np.linalg.norm(old[-1] - old[0]))
        new_endpoint = float(np.linalg.norm(new[-1] - new[0]))
        if not np.allclose(new_steps, steps, atol=atol, rtol=0) or not np.isclose(
            new_endpoint, old_endpoint, atol=atol, rtol=0
        ):
            raise ValueError(f"{name}: rigid transform changed a step or endpoint distance")
        frames = [frame for frame, _ in keys]
        series[name] = {
            "count": len(keys),
            "first_frame": frames[0],
            "last_frame": frames[-1],
            "first_timestamp_ns": keys[0][1],
            "last_timestamp_ns": keys[-1][1],
            "gaps": [[a, b] for a, b in zip(frames, frames[1:], strict=False) if b > a + 1],
            "path_length_m": float(steps.sum()),
            "endpoint_distance_m": old_endpoint,
            "max_step_change_m": float(np.max(np.abs(steps - new_steps), initial=0.0)),
            "endpoint_change_m": abs(old_endpoint - new_endpoint),
        }
    for left, right in combinations(before, 2):
        shared = sorted(before[left].keys() & before[right].keys())
        if not shared:
            continue
        old = np.array([np.linalg.norm(before[left][k] - before[right][k]) for k in shared])
        new = np.array([np.linalg.norm(after[left][k] - after[right][k]) for k in shared])
        if not np.allclose(new, old, atol=atol, rtol=0):
            raise ValueError(f"{left} / {right}: rigid transform changed a matched distance")
        errors[f"{left} / {right}"] = {
            "matched_count": len(shared),
            "rmse_before_m": float(np.sqrt(np.mean(old**2))),
            "rmse_after_m": float(np.sqrt(np.mean(new**2))),
            "endpoint_error_before_m": float(old[-1]),
            "endpoint_error_after_m": float(new[-1]),
            "max_distance_change_m": float(np.max(np.abs(old - new))),
        }
    return {"series": series, "matched_position_errors": errors}
