"""Versioned reliability-weight artifact for the two-frame spatial selector."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from channels.rgbd.reliability.scoring import (
    DEFORMATION_SCALE_PX,
    MIN_NEIGHBORS,
    NEIGHBORHOOD_PX,
    RESIDUAL_SCALE_PX,
    SPATIAL_SCALE_PX,
    TEMPORAL_SCALE_PX,
    ReliabilityWeights,
)

SCHEMA_VERSION = 1
SPATIAL_PAIR = "spatial_pair"


@dataclass(frozen=True)
class WeightArtifact:
    """One frozen spatial-pair configuration and the experiment that chose it."""

    schema_version: int
    model: str
    weights: ReliabilityWeights
    radius_px: float
    min_neighbors: int
    retain_fraction: float
    residual_scale_px: float
    spatial_scale_px: float
    deformation_scale_px: float
    temporal_scale_px: float
    selected_alpha: float | None
    selection_status: str
    split_hash: str
    config_hash: str
    input_hash: str
    source_revision: str
    profile: str = ""


def dump_weight_artifact(path: Path, artifact: WeightArtifact) -> None:
    """Write ``artifact`` atomically."""
    payload = {
        "schema_version": artifact.schema_version,
        "model": artifact.model,
        "weights": {
            "spatial": artifact.weights.spatial,
            "deformation": artifact.weights.deformation,
            "temporal": artifact.weights.temporal,
            "persistence": artifact.weights.persistence,
            "depth": artifact.weights.depth,
            "appearance": artifact.weights.appearance,
        },
        "baseline": artifact.weights.baseline,
        "scales": {
            "residual_px": artifact.residual_scale_px,
            "spatial_px": artifact.spatial_scale_px,
            "deformation_px": artifact.deformation_scale_px,
            "temporal_px": artifact.temporal_scale_px,
        },
        "radius_px": artifact.radius_px,
        "min_neighbors": artifact.min_neighbors,
        "retain_fraction": artifact.retain_fraction,
        "selected_alpha": artifact.selected_alpha,
        "selection_status": artifact.selection_status,
        "split_hash": artifact.split_hash,
        "config_hash": artifact.config_hash,
        "input_hash": artifact.input_hash,
        "source_revision": artifact.source_revision,
        "profile": artifact.profile,
    }
    _write_json(path, cast("dict[str, object]", payload))


def load_weight_artifact(path: Path) -> WeightArtifact:
    """Read a spatial-pair artifact. Invalid files raise ``ValueError``."""
    document = _object_dict(json.loads(path.read_text(encoding="utf-8")), path)
    schema = document.get("schema_version")
    model = document.get("model")
    if schema != SCHEMA_VERSION:
        raise ValueError(f"{path} has schema {schema!r}; expected {SCHEMA_VERSION}")
    if model != SPATIAL_PAIR:
        raise ValueError(f"{path} model {model!r} is not supported; expected {SPATIAL_PAIR}")
    weights = _object_dict(document.get("weights"), path)
    parsed = ReliabilityWeights(
        spatial=_number(weights, "spatial", path),
        deformation=_number(weights, "deformation", path),
        temporal=_number(weights, "temporal", path),
        persistence=_number(weights, "persistence", path),
        depth=_number(weights, "depth", path),
        appearance=_number(weights, "appearance", path),
        baseline=_number(document, "baseline", path),
    )
    radius = _number(document, "radius_px", path)
    retain = _number(document, "retain_fraction", path)
    neighbors = document.get("min_neighbors")
    if isinstance(neighbors, bool) or not isinstance(neighbors, int) or neighbors < 1:
        raise ValueError(f"{path} min_neighbors must be an integer >= 1")
    if radius <= 0.0:
        raise ValueError(f"{path} radius_px must be positive")
    if not 0.0 <= retain <= 1.0:
        raise ValueError(f"{path} retain_fraction must be in [0, 1]")
    scales = _object_dict(document.get("scales"), path)
    alpha = document.get("selected_alpha")
    selected = None if alpha is None else _finite(alpha, "selected_alpha", path)
    status = document.get("selection_status")
    if not isinstance(status, str) or not status:
        raise ValueError(f"{path} is missing selection_status")
    return WeightArtifact(
        SCHEMA_VERSION,
        SPATIAL_PAIR,
        parsed,
        radius,
        neighbors,
        retain,
        _number(scales, "residual_px", path),
        _number(scales, "spatial_px", path),
        _number(scales, "deformation_px", path),
        _number(scales, "temporal_px", path),
        selected,
        status,
        _text(document, "split_hash", path),
        _text(document, "config_hash", path),
        _text(document, "input_hash", path),
        _text(document, "source_revision", path),
        _optional_text(document.get("profile")),
    )


def default_artifact(
    weights: ReliabilityWeights,
    *,
    selected_alpha: float | None,
    selection_status: str,
    split_hash: str,
    config_hash: str,
    input_hash: str,
    source_revision: str,
    retain_fraction: float = 0.9,
    profile: str = "",
) -> WeightArtifact:
    """An artifact that keeps the current cue scales and neighborhood."""
    return WeightArtifact(
        SCHEMA_VERSION,
        SPATIAL_PAIR,
        weights,
        NEIGHBORHOOD_PX,
        MIN_NEIGHBORS,
        retain_fraction,
        RESIDUAL_SCALE_PX,
        SPATIAL_SCALE_PX,
        DEFORMATION_SCALE_PX,
        TEMPORAL_SCALE_PX,
        selected_alpha,
        selection_status,
        split_hash,
        config_hash,
        input_hash,
        source_revision,
        profile,
    )


def document_hash(payload: object) -> str:
    """Stable SHA-256 of a JSON document."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _object_dict(value: object, path: Path) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return cast("dict[str, object]", value)


def _number(document: object, name: str, path: Path) -> float:
    mapping = _object_dict(document, path)
    if name not in mapping:
        raise ValueError(f"{path} is missing {name}")
    return _finite(mapping[name], name, path)


def _finite(value: object, name: str, path: Path) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{path} {name} must be a number")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{path} {name} must be finite")
    return number


def _optional_text(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("profile must be text")
    return value


def _text(document: dict[str, object], name: str, path: Path) -> str:
    value = document.get(name)
    if not isinstance(value, str):
        raise ValueError(f"{path} is missing {name}")
    return value
