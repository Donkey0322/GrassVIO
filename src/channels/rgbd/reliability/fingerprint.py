"""Layered experiment fingerprints.

A Git revision is not an identity. Each layer hashes the values that can
change its outputs. Plot style is intentionally absent: redrawing must not
invalidate poses.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


def digest_text(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def completed_table(
    marker: dict[str, object],
    path: Path,
    schedule: str,
    columns: tuple[str, ...],
) -> bool:
    """A done marker is reusable only when the table digest, schema, and rows match."""
    if marker.get("schedule") != schedule or marker.get("status") != "complete":
        return False
    if not path.is_file() or marker.get("digest") != file_digest(path):
        return False
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        count = sum(1 for _row in reader)
    rows = marker.get("rows", -1)
    if isinstance(rows, bool) or not isinstance(rows, int):
        return False
    return header == columns and count == rows


def code_digest(paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class LayerInputs:
    """Resolved values for one scheduled experiment, not filenames alone."""

    source_sha256: str
    views: str
    field: str
    border_px: str
    interval_ns: str
    calibration: str
    renderer_version: str
    renderer_code: str
    sift: str
    opencv_version: str
    matcher_code: str
    label_tolerances: str
    label_code: str
    prior_version: str
    cue_scales: str
    cue_code: str
    weights_sha256: str
    selector: str
    solver: str
    solver_code: str
    objective: str
    guardrails: str
    tolerances: str
    metric_code: str


def layer_hashes(inputs: LayerInputs) -> dict[str, str]:
    """Return render, match, label, cue, score, pose, and metric identities."""
    render = digest_text(
        "|".join(
            (
                inputs.source_sha256,
                inputs.views,
                inputs.field,
                inputs.border_px,
                inputs.interval_ns,
                inputs.calibration,
                inputs.renderer_version,
                inputs.renderer_code,
            )
        )
    )
    matches = digest_text(
        "|".join((render, inputs.sift, inputs.opencv_version, inputs.matcher_code))
    )
    labels = digest_text("|".join((matches, inputs.label_tolerances, inputs.label_code)))
    cues = digest_text(
        "|".join(
            (matches, inputs.prior_version, inputs.cue_scales, inputs.calibration, inputs.cue_code)
        )
    )
    scores = digest_text("|".join((cues, inputs.weights_sha256, inputs.selector)))
    poses = digest_text("|".join((matches, inputs.calibration, inputs.solver, inputs.solver_code)))
    metrics = digest_text(
        "|".join(
            (
                poses,
                scores,
                inputs.objective,
                inputs.guardrails,
                inputs.tolerances,
                inputs.metric_code,
            )
        )
    )
    return {
        "render": render,
        "matches": matches,
        "labels": labels,
        "cues": cues,
        "scores": scores,
        "poses": poses,
        "metrics": metrics,
    }


def canonical_json(document: object) -> str:
    return json.dumps(document, sort_keys=True, separators=(",", ":"), default=str)


def schedule_hash(document: object) -> str:
    return digest_text(canonical_json(document))


# Pins describe the code and calibration that produced the existing simulation
# and match caches. A later edit no longer matches, so those caches are not reused.
LEGACY_MATCHER_CODE = "a6c1d2d9e73983f5d9bf738019204bf59227df3cabc803a4f270314f506e491b"
LEGACY_SOLVER_CODE = "05fc9c0e5709dcf2b7e82b78205d96b6d504243ca5bca4d818b3f81e6f8bdcb5"
LEGACY_RENDERER_CODE = "845acd4d9ec9b52913f248598a3e5d2ce30121afabf2fd594e275be82333d71f"
LEGACY_CALIBRATION = "1fe442aa0a930e963ec6d9dd027522926dab1b8ecebdf15b0e497892ca456a51"
LEGACY_CUE_SCALES = (4.0, 4.0, 4.0, 4.0, 80.0, 4)


def legacy_cache_allowed(current: str, pinned: str) -> bool:
    """A cache without its own code hash is usable only while that code is unchanged."""
    return current == pinned
