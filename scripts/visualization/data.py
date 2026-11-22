"""Load precomputed motion tables for the synchronized visualization app.

The visualization never opens a DB3 bag and never reruns pose estimation. It consumes
the CSV products already written by the GrassVIO and OpenVINS analysis scripts.
"""

from __future__ import annotations

import csv
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from extract.repo import repo_root

AXES = ("x", "y", "z")
SOURCE_KEYS = ("raw_imu", "compensated", "visual")


class VisualizationDataError(RuntimeError):
    """Raised when an analyzed recording cannot be loaded by the visualizer."""


@dataclass(frozen=True)
class VideoProbe:
    """Video properties used to map playback progress onto analyzed samples."""

    fps: float
    frame_count: int
    duration_s: float
    width: int
    height: int


@dataclass(frozen=True)
class PreparedVideo:
    """A local video path that a browser can stream."""

    path: Path
    generated: bool


@dataclass(frozen=True)
class Paths:
    """Resolved inputs for one visualization session."""

    dataset: Path
    tracks: Path
    preview: Path
    openvins: Path | None


@dataclass
class MotionTable:
    """Per-frame translation and rotation values for the three compared sources."""

    frames: list[int]
    times_s: list[float]
    translations: dict[str, list[list[float] | None]]
    rotations: dict[str, list[list[float] | None]]
    translation_label: str
    rotation_label: str
    notices: list[str]
    openvins_anchor_frame: int | None


def _number(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _read_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise VisualizationDataError(f"analysis table not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise VisualizationDataError(f"{path} has no CSV header")
        missing = required - set(reader.fieldnames)
        if missing:
            raise VisualizationDataError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise VisualizationDataError(f"{path} has no data rows")
    return rows


def _first_columns(
    rows: list[dict[str, str]],
    candidates: tuple[tuple[str, str], ...],
) -> tuple[str, dict[str, str]]:
    columns = set(rows[0])
    for name, template in candidates:
        if all(template.format(axis=axis) in columns for axis in AXES):
            return name, {axis: template.format(axis=axis) for axis in AXES}
    expected = ", ".join(template.format(axis="x") for _, template in candidates)
    raise VisualizationDataError(f"no supported columns found; expected one of: {expected}")


def _vectors(
    rows: list[dict[str, str]],
    columns: dict[str, str],
) -> list[list[float] | None]:
    values: list[list[float] | None] = []
    for row in rows:
        vector = [_number(row.get(columns[axis])) for axis in AXES]
        if any(value is None for value in vector):
            values.append(None)
        else:
            values.append(cast(list[float], vector))
    return values


def _load_motion_table(tracks: Path, base_tracks: Path | None) -> MotionTable:
    rows = _read_rows(tracks, {"frame", "t_s"})
    rows.sort(key=lambda row: int(row["frame"]))
    frames: list[int] = []
    times_s: list[float] = []
    for row in rows:
        try:
            frame = int(row["frame"])
            time_s = float(row["t_s"])
        except (TypeError, ValueError) as error:
            raise VisualizationDataError(f"{tracks} contains an invalid frame/time row") from error
        if not math.isfinite(time_s):
            raise VisualizationDataError(f"{tracks} contains a non-finite time")
        frames.append(frame)
        times_s.append(time_s)

    notices: list[str] = []
    _, raw_translation_columns = _first_columns(
        rows,
        (
            ("IMU RAW", "raw_translation_{axis}_m"),
            ("IMU RAW", "imu_translation_{axis}_m"),
        ),
    )
    translation_label, compensated_translation_columns = _first_columns(
        rows,
        (
            ("OpenVINS", "openvins_translation_{axis}_m"),
            ("GrassVIO compensated", "compensated_translation_{axis}_m"),
        ),
    )
    _, visual_translation_columns = _first_columns(
        rows,
        (
            ("Visual RGB-D", "visual_translation_{axis}_m"),
            ("Visual RGB-D", "rgbd_{axis}_m"),
        ),
    )
    _, raw_rotation_columns = _first_columns(
        rows,
        (
            ("IMU RAW", "raw_rotation_{axis}_deg"),
            ("IMU RAW", "imu_rotation_{axis}_deg"),
            ("IMU RAW", "imu_rot_{axis}_deg"),
        ),
    )
    _, visual_rotation_columns = _first_columns(
        rows,
        (
            ("Visual RGB-D", "visual_rotation_{axis}_deg"),
            ("Visual RGB-D", "rgbd_rotation_{axis}_deg"),
            ("Visual RGB-D", "rgbd_rot_{axis}_deg"),
        ),
    )
    grassvio_rotation_candidates = (
        ("GrassVIO", "grassvio_rotation_{axis}_deg"),
        ("GrassVIO", "compensated_rotation_{axis}_deg"),
        ("GrassVIO", "compensated_rot_{axis}_deg"),
    )
    try:
        rotation_label, compensated_rotation_columns = _first_columns(
            rows,
            grassvio_rotation_candidates,
        )
        compensated_rotations = _vectors(rows, compensated_rotation_columns)
    except VisualizationDataError:
        if base_tracks is None or base_tracks == tracks:
            raise
        fallback_rows = _read_rows(base_tracks, {"frame"})
        fallback_rows.sort(key=lambda row: int(row["frame"]))
        rotation_label, compensated_rotation_columns = _first_columns(
            fallback_rows,
            grassvio_rotation_candidates,
        )
        fallback_by_frame = {
            int(row["frame"]): value
            for row, value in zip(
                fallback_rows,
                _vectors(fallback_rows, compensated_rotation_columns),
                strict=True,
            )
        }
        compensated_rotations = [fallback_by_frame.get(frame) for frame in frames]
        notices.append(f"Rotation compensation uses GrassVIO values from {base_tracks.name}.")

    translations = {
        "raw_imu": _vectors(rows, raw_translation_columns),
        "compensated": _vectors(rows, compensated_translation_columns),
        "visual": _vectors(rows, visual_translation_columns),
    }
    rotations = {
        "raw_imu": _vectors(rows, raw_rotation_columns),
        "compensated": compensated_rotations,
        "visual": _vectors(rows, visual_rotation_columns),
    }
    anchor_frame = next(
        (
            frame
            for frame, value in zip(frames, translations["compensated"], strict=True)
            if value is not None
        ),
        None,
    )
    if translation_label != "OpenVINS":
        notices.append(
            "The compensated translation channel uses the GrassVIO table because the merged "
            "OpenVINS translation table was not found."
        )

    return MotionTable(
        frames=frames,
        times_s=times_s,
        translations=translations,
        rotations=rotations,
        translation_label=translation_label,
        rotation_label=rotation_label,
        notices=notices,
        openvins_anchor_frame=anchor_frame,
    )


def find_tracks(dataset: Path, explicit: Path | None = None) -> Path:
    if explicit is not None:
        path = explicit.resolve()
        if not path.is_file():
            raise VisualizationDataError(f"analysis table not found: {path}")
        return path
    for name in ("drift_axes_openvins.csv", "drift_axes.csv"):
        path = dataset / name
        if path.is_file():
            return path
    raise VisualizationDataError(
        f"no drift_axes_openvins.csv or drift_axes.csv found under {dataset}"
    )


def find_openvins(dataset: Path, explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        path = explicit.resolve()
        if not path.is_file():
            raise VisualizationDataError(f"OpenVINS trajectory not found: {path}")
        return path
    candidate = (
        repo_root()
        / "out"
        / "analysis"
        / "openvins"
        / dataset.name
        / "runtime"
        / "openvins_camera_trajectory.csv"
    )
    return candidate if candidate.is_file() else None


def find_preview(dataset: Path, explicit: Path | None = None) -> Path:
    if explicit is not None:
        path = explicit.resolve()
        if not path.is_file():
            raise VisualizationDataError(f"preview video not found: {path}")
        return path
    direct = dataset / "preview.mp4"
    if direct.is_file():
        return direct
    preview_root = repo_root() / "out" / "preview"
    if preview_root.is_dir():
        matches = sorted(
            preview_root.rglob(f"{dataset.name}.mp4"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if matches:
            return matches[0]
    docs = repo_root() / "docs" / f"preview_{dataset.name}.mp4"
    if docs.is_file():
        return docs
    raise VisualizationDataError(f"no preview video found for {dataset.name}; pass --preview PATH")


def resolve_paths(
    dataset: Path,
    *,
    tracks: Path | None = None,
    preview: Path | None = None,
    openvins: Path | None = None,
) -> Paths:
    resolved_dataset = dataset.resolve()
    if not resolved_dataset.is_dir():
        raise VisualizationDataError(f"dataset directory not found: {resolved_dataset}")
    return Paths(
        dataset=resolved_dataset,
        tracks=find_tracks(resolved_dataset, tracks),
        preview=find_preview(resolved_dataset, preview),
        openvins=find_openvins(resolved_dataset, openvins),
    )


def probe_video(path: Path) -> VideoProbe:
    try:
        import cv2
    except ImportError as error:
        raise VisualizationDataError("OpenCV is required to inspect the preview video") from error
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VisualizationDataError(f"OpenCV could not open preview video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    if frame_count <= 0:
        raise VisualizationDataError(f"preview video has no decodable frames: {path}")
    return VideoProbe(
        fps=fps,
        frame_count=frame_count,
        duration_s=frame_count / fps,
        width=width,
        height=height,
    )


def _video_fourcc(path: Path) -> str:
    try:
        import cv2
    except ImportError as error:
        raise VisualizationDataError("OpenCV is required to inspect the preview video") from error
    capture = cv2.VideoCapture(str(path))
    try:
        value = int(capture.get(cv2.CAP_PROP_FOURCC))
    finally:
        capture.release()
    return "".join(chr((value >> (8 * index)) & 0xFF) for index in range(4))


def prepare_browser_video(
    source: Path,
    recording: str,
    *,
    cache_root: Path | None = None,
) -> PreparedVideo:
    """Return an H.264 MP4, converting legacy OpenCV MPEG-4 video once if needed."""
    browser_safe = {"avc1", "h264", "x264", "av01"}
    if _video_fourcc(source).lower() in browser_safe:
        return PreparedVideo(source, generated=False)

    root = cache_root or (repo_root() / "out" / "visualization" / "cache")
    destination = root / recording / "preview-h264.mp4"
    if (
        destination.is_file()
        and destination.stat().st_size > 1024
        and destination.stat().st_mtime_ns >= source.stat().st_mtime_ns
    ):
        return PreparedVideo(destination, generated=False)

    try:
        import imageio_ffmpeg  # pyright: ignore[reportMissingTypeStubs]
    except ImportError as error:
        raise VisualizationDataError(
            "imageio-ffmpeg is required to convert the preview to browser-compatible H.264"
        ) from error
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.stem}.{os.getpid()}.part.mp4")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "unknown FFmpeg error").strip()
            raise VisualizationDataError(f"preview transcoding failed: {detail[-1200:]}")
        if not temporary.is_file() or temporary.stat().st_size <= 1024:
            raise VisualizationDataError("preview transcoding produced no usable video")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return PreparedVideo(destination, generated=True)


def build_session(paths: Paths) -> dict[str, Any]:
    """Build the JSON payload consumed by the browser visualization."""
    base_tracks = paths.dataset / "drift_axes.csv"
    table = _load_motion_table(
        paths.tracks,
        base_tracks if base_tracks.is_file() else None,
    )
    video = probe_video(paths.preview)
    availability = {
        "translation": {
            source: sum(value is not None for value in table.translations[source])
            for source in SOURCE_KEYS
        },
        "rotation": {
            source: sum(value is not None for value in table.rotations[source])
            for source in SOURCE_KEYS
        },
    }
    return {
        "recording": paths.dataset.name,
        "dataset": str(paths.dataset),
        "analysis_table": str(paths.tracks),
        "openvins_trajectory": str(paths.openvins) if paths.openvins else None,
        "source_labels": {
            "translation": {
                "raw_imu": "IMU RAW",
                "compensated": table.translation_label,
                "visual": "Visual RGB-D",
            },
            "rotation": {
                "raw_imu": "IMU RAW",
                "compensated": table.rotation_label,
                "visual": "Visual RGB-D",
            },
        },
        "video": {
            "url": "/media",
            "fps": video.fps,
            "frame_count": video.frame_count,
            "duration_s": video.duration_s,
            "width": video.width,
            "height": video.height,
            "name": paths.preview.name,
        },
        "timing": {
            "start_frame": table.frames[0],
            "end_frame": table.frames[-1],
            "start_s": table.times_s[0],
            "end_s": table.times_s[-1],
            "samples": len(table.frames),
            "openvins_anchor_frame": table.openvins_anchor_frame,
        },
        "availability": availability,
        "notices": table.notices,
        "samples": {
            "frame": table.frames,
            "time_s": table.times_s,
            "translation_m": table.translations,
            "rotation_deg": table.rotations,
        },
    }
