"""Play a recording, or one labeled segment, from the original RGB frames.

Looks for an existing preview first, then builds one from extracted RGB, and
extracts the selected bag only when those frames are missing.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import select
import shutil
import subprocess
import sys
import termios
import tty
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from extract_bag.cdr import BagError  # noqa: E402
from extract_bag.images import write_preview  # noqa: E402
from extract_bag.main import extract  # noqa: E402


@dataclass(frozen=True)
class RecordingInfo:
    recording: str
    source_path: str
    frame_count: int
    camera: str
    wind: str
    review: str


@dataclass(frozen=True)
class SegmentInfo:
    recording: str
    start_frame: int
    end_frame: int
    camera_motion: str
    wind: str
    review_state: str
    start_s: str
    end_s: str


@dataclass(frozen=True)
class PreviewResult:
    path: Path
    start_frame: int
    end_frame: int
    start_s: str
    end_s: str
    source: str


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Play a GrassVIO recording or a labeled segment.")
    parser.add_argument("recording", nargs="?", help="Recording id or a path to a .db3 file.")
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument(
        "--open",
        choices=("player", "ide"),
        default="player",
        help="player opens the system video app. ide tries the current Cursor window first.",
    )
    parser.add_argument(
        "--no-open", action="store_true", help="Write the video and do not open it."
    )
    parser.add_argument("--list", action="store_true", help="List recordings and labeled segments.")
    parser.add_argument("--data", type=Path, default=_ROOT / "data")
    parser.add_argument("--labels", type=Path, default=_ROOT / "data" / "recording_labels")
    parser.add_argument("--source", type=Path, default=_ROOT / "out" / "source")
    parser.add_argument("--out", type=Path, default=_ROOT / "out" / "previews")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        recordings, segments = load_catalog(args.labels)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.list:
        print(format_catalog(recordings, segments))
        return 0
    if (args.start_frame is None) != (args.end_frame is None):
        print("error: pass both --start-frame and --end-frame, or neither.", file=sys.stderr)
        return 2
    try:
        choice = _choose(
            args.recording, args.start_frame, args.end_frame, recordings, segments, args.data
        )
    except (ValueError, EOFError) as exc:
        text = str(exc)
        if text == "cancelled":
            print("Selection cancelled.")
            return 0
        print(f"error: {text}", file=sys.stderr)
        return 2
    if choice is None:
        print(
            "No recording selected. This terminal is not interactive.\n"
            "  python preview --list\n"
            "  python preview <recording_id>\n"
            "  python preview <recording_id> --start-frame N --end-frame M",
            file=sys.stderr,
        )
        return 2
    recording, start, end, start_s, end_s = choice
    try:
        result = make_preview(
            recording,
            start,
            end,
            start_s,
            end_s,
            args.data,
            args.source,
            args.out,
            recordings,
        )
    except (BagError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"preview: {result.path.resolve()}")
    print(f"frames: {result.start_frame}-{result.end_frame} inclusive")
    if result.start_s or result.end_s:
        print(f"time: {result.start_s or '?'} s to {result.end_s or '?'} s")
    print(f"source: {result.source}")
    if not args.no_open:
        opened = reveal(result.path, args.open)
        print(f"opened: {opened}")
    return 0


def load_catalog(labels: Path) -> tuple[list[RecordingInfo], list[SegmentInfo]]:
    recordings_path = labels / "recordings.csv"
    segments_path = labels / "segments.csv"
    if not recordings_path.is_file():
        raise FileNotFoundError(f"recording table not found: {recordings_path}")
    if not segments_path.is_file():
        raise FileNotFoundError(f"segment table not found: {segments_path}")
    recordings: list[RecordingInfo] = []
    with recordings_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            recordings.append(
                RecordingInfo(
                    row["recording"],
                    row.get("source_path", ""),
                    int(row["rgb_frame_count"]),
                    row.get("camera_summary", ""),
                    row.get("wind_summary", ""),
                    row.get("review_state", ""),
                )
            )
    segments: list[SegmentInfo] = []
    with segments_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            segments.append(
                SegmentInfo(
                    row["recording"],
                    int(row["start_frame"]),
                    int(row["end_frame"]),
                    row.get("camera_motion", ""),
                    row.get("wind", ""),
                    row.get("review_state", ""),
                    row.get("start_s", ""),
                    row.get("end_s", ""),
                )
            )
    return recordings, segments


def format_catalog(recordings: list[RecordingInfo], segments: list[SegmentInfo]) -> str:
    lines = ["Recordings:"]
    for index, item in enumerate(recordings, start=1):
        lines.append(f"{index}. {_recording_text(item)}")
        for segment in segments:
            if segment.recording == item.recording:
                lines.append(f"    {_segment_text(segment)}")
    return "\n".join(lines)


def make_preview(
    recording: str,
    start: int,
    end: int,
    start_s: str,
    end_s: str,
    data: Path,
    source: Path,
    out: Path,
    recordings: list[RecordingInfo],
) -> PreviewResult:
    known = next((item for item in recordings if item.recording == recording), None)
    if known is not None and (start < 0 or end >= known.frame_count or start > end):
        raise ValueError(
            f"Frame range {start}-{end} is outside 0-{known.frame_count - 1} "
            f"for {recording}. Both ends are included."
        )
    dataset = source / recording
    token = _rgb_token(dataset, start, end)
    stored = _stored_preview(out / recording, start, end)
    if stored is not None and _sidecar_matches(stored, start, end, token):
        shown = _shown_times(dataset, start, end, start_s, end_s)
        return PreviewResult(stored, start, end, shown[0], shown[1], "reused preview")
    full = known is not None and start == 0 and end == known.frame_count - 1
    extract_preview = dataset / "preview.mp4"
    if (
        full
        and extract_preview.is_file()
        and token is not None
        and token[0] <= extract_preview.stat().st_mtime
    ):
        destination = _preview_path(out / recording, start, end)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.resolve() != extract_preview.resolve():
            shutil.copy2(extract_preview, destination)
        _remember(destination, start, end, token)
        shown = _shown_times(dataset, start, end, start_s, end_s)
        return PreviewResult(destination, start, end, shown[0], shown[1], "reused preview")
    if _rgb_ready(dataset, start, end):
        path = _render(dataset, out / recording, start, end, token)
        times = _times(dataset, start, end)
        return PreviewResult(
            path, start, end, times[0] or start_s, times[1] or end_s, "extracted RGB"
        )
    bag = _bag_path(data, recording, known)
    if not bag.is_file():
        raise FileNotFoundError(f"No bag at {bag} and no RGB frames for {recording} {start}-{end}.")
    extract(bag, dataset, False)
    if known is None:
        count = _frame_count(dataset)
        if start < 0 or end >= count or start > end:
            raise ValueError(f"Frame range {start}-{end} is outside 0-{count - 1} for {recording}.")
    if not _rgb_ready(dataset, start, end):
        raise FileNotFoundError(
            f"Extraction did not produce RGB frame {start} through {end} in {dataset / 'rgb'}."
        )
    token = _rgb_token(dataset, start, end)
    path = _render(dataset, out / recording, start, end, token)
    times = _times(dataset, start, end)
    return PreviewResult(path, start, end, times[0] or start_s, times[1] or end_s, "extracted bag")


def reveal(path: Path, mode: str) -> str:
    if mode == "ide":
        cursor = shutil.which("cursor")
        if cursor is not None:
            completed = subprocess.run([cursor, "--reuse-window", str(path)], check=False)
            if completed.returncode == 0:
                return "cursor"
        print("Could not open the video in Cursor. Opening the system player.", file=sys.stderr)
    if sys.platform == "darwin":
        completed = subprocess.run(["open", str(path)], check=False)
        if completed.returncode != 0:
            raise OSError(f"open failed for {path}")
        return "player"
    opener = shutil.which("xdg-open")
    if opener is None:
        raise OSError(f"No video player command found. The file is {path}")
    subprocess.run([opener, str(path)], check=False)
    return "player"


def _choose(
    requested: str | None,
    start: int | None,
    end: int | None,
    recordings: list[RecordingInfo],
    segments: list[SegmentInfo],
    data: Path,
) -> tuple[str, int, int, str, str] | None:
    if requested:
        recording = _recording_id(requested, recordings, data)
        known = next((item for item in recordings if item.recording == recording), None)
        if start is not None and end is not None:
            return recording, start, end, "", ""
        if known is None:
            raise ValueError(
                f"Unknown recording {recording}. It is not in recordings.csv. "
                "Pass --start-frame and --end-frame."
            )
        return recording, 0, known.frame_count - 1, "0.000", ""
    if not sys.stdin.isatty():
        return None
    if not recordings:
        raise ValueError("recordings.csv has no rows")
    picked = _pick("Recordings", [_recording_text(item) for item in recordings])
    if picked is None:
        raise ValueError("cancelled")
    item = recordings[picked]
    own = [segment for segment in segments if segment.recording == item.recording]
    choices = [f"whole recording  {_recording_text(item)}"]
    choices.extend(_segment_text(segment) for segment in own)
    clip = _pick(item.recording, choices)
    if clip is None:
        raise ValueError("cancelled")
    if clip == 0:
        return item.recording, 0, item.frame_count - 1, "0.000", ""
    segment = own[clip - 1]
    return (
        item.recording,
        segment.start_frame,
        segment.end_frame,
        segment.start_s,
        segment.end_s,
    )


def _visible_range(count: int, window: int, index: int) -> tuple[int, int]:
    shown = max(1, min(window, count))
    start = min(max(index - shown // 2, 0), count - shown)
    return start, start + shown


def _pick(title: str, lines: list[str]) -> int | None:
    if not lines:
        raise ValueError("nothing to choose")
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    index = 0
    try:
        tty.setcbreak(fd)
        while True:
            _draw_menu(title, lines, index)
            key = _read_key(fd)
            if key == "up":
                index = (index - 1) % len(lines)
            elif key == "down":
                index = (index + 1) % len(lines)
            elif key == "enter":
                return index
            elif key == "esc":
                return None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()


def _draw_menu(title: str, lines: list[str], index: int) -> None:
    window = max(shutil.get_terminal_size().lines - 4, 1)
    start, stop = _visible_range(len(lines), window, index)
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.write(f"{title}\n")
    sys.stdout.write("↑ ↓ move    Enter select    Esc cancel\n\n")
    for row in range(start, stop):
        text = lines[row]
        if row == index:
            sys.stdout.write(f"\033[7m> {text}\033[0m\n")
        else:
            sys.stdout.write(f"  {text}\n")
    if start > 0 or stop < len(lines):
        sys.stdout.write(f"\n{start + 1}-{stop} of {len(lines)}\n")
    sys.stdout.flush()


def _read_key(fd: int) -> str:
    first = os.read(fd, 1)
    if not first:
        raise EOFError("cancelled")
    if first in {b"\r", b"\n"}:
        return "enter"
    if first != b"\x1b":
        return ""
    ready, _, _ = select.select([fd], [], [], 0.05)
    if not ready:
        return "esc"
    second = os.read(fd, 1)
    if second not in {b"[", b"O"}:
        return "esc"
    third = os.read(fd, 1)
    if third == b"A":
        return "up"
    if third == b"B":
        return "down"
    return ""


def _recording_id(requested: str, recordings: list[RecordingInfo], data: Path) -> str:
    path = Path(requested)
    if path.suffix == ".db3":
        return path.stem
    known = {item.recording for item in recordings}
    if requested in known or (data / f"{requested}.db3").is_file():
        return requested
    raise ValueError(
        f"Unknown recording {requested}. Run python preview --list, or pass a .db3 path."
    )


def _bag_path(data: Path, recording: str, known: RecordingInfo | None) -> Path:
    if known is not None and known.source_path:
        candidate = Path(known.source_path)
        if not candidate.is_absolute():
            candidate = _ROOT / candidate
        if candidate.is_file():
            return candidate
    return data / f"{recording}.db3"


def _recording_text(item: RecordingInfo) -> str:
    last = max(item.frame_count - 1, 0)
    return (
        f"{item.recording}  frames 0-{last}  camera {item.camera}  "
        f"wind {item.wind}  review {item.review}"
    )


def _segment_text(segment: SegmentInfo) -> str:
    return (
        f"frames {segment.start_frame}-{segment.end_frame}  "
        f"camera {segment.camera_motion}  wind {segment.wind}  review {segment.review_state}"
    )


def _preview_path(directory: Path, start: int, end: int) -> Path:
    return directory / f"f{start:06d}-{end:06d}.mp4"


def _stored_preview(directory: Path, start: int, end: int) -> Path | None:
    path = _preview_path(directory, start, end)
    return path if path.is_file() else None


def _sidecar_matches(video: Path, start: int, end: int, token: tuple[float, int] | None) -> bool:
    sidecar = video.with_suffix(".json")
    if not sidecar.is_file():
        return False
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    if payload.get("start_frame") != start or payload.get("end_frame") != end:
        return False
    if token is None:
        return True
    return payload.get("rgb_mtime") == token[0] and payload.get("rgb_count") == token[1]


def _remember(video: Path, start: int, end: int, token: tuple[float, int] | None) -> None:
    payload = {
        "start_frame": start,
        "end_frame": end,
        "rgb_mtime": None if token is None else token[0],
        "rgb_count": None if token is None else token[1],
    }
    video.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _rgb_ready(dataset: Path, start: int, end: int) -> bool:
    rows = _rgb_rows(dataset)
    if not rows:
        return False
    by_index = {int(row["index"]): row["filename"] for row in rows if row.get("index")}
    wanted = range(start, end + 1)
    if any(index not in by_index for index in wanted):
        return False
    return all((dataset / "rgb" / by_index[index]).is_file() for index in wanted)


def _rgb_token(dataset: Path, start: int, end: int) -> tuple[float, int] | None:
    if not _rgb_ready(dataset, start, end):
        return None
    rows = _rgb_rows(dataset)
    by_index = {int(row["index"]): row["filename"] for row in rows}
    newest = 0.0
    count = 0
    for index in range(start, end + 1):
        stamp = (dataset / "rgb" / by_index[index]).stat().st_mtime
        newest = max(newest, stamp)
        count += 1
    return newest, count


def _render(
    dataset: Path,
    directory: Path,
    start: int,
    end: int,
    token: tuple[float, int] | None,
) -> Path:
    rows = _rgb_rows(dataset)
    by_index = {int(row["index"]): row for row in rows}
    filename = by_index[start]["filename"]
    digits = len(Path(filename).stem)
    stamps = [int(by_index[index]["global_timestamp_ns"]) for index in range(start, end + 1)]
    directory.mkdir(parents=True, exist_ok=True)
    destination = _preview_path(directory, start, end)
    write_preview(
        dataset / "rgb",
        destination,
        _fps(stamps),
        digits,
        start_number=start,
        frame_count=end - start + 1,
    )
    _remember(destination, start, end, token)
    return destination


def _shown_times(dataset: Path, start: int, end: int, start_s: str, end_s: str) -> tuple[str, str]:
    if start_s and end_s:
        return start_s, end_s
    try:
        return _times(dataset, start, end)
    except (KeyError, ValueError, OSError):
        return start_s, end_s


def _times(dataset: Path, start: int, end: int) -> tuple[str, str]:
    rows = _rgb_rows(dataset)
    by_index = {int(row["index"]): row for row in rows}
    first = int(by_index[start]["global_timestamp_ns"])
    last = int(by_index[end]["global_timestamp_ns"])
    origin = int(by_index[min(by_index)]["global_timestamp_ns"])
    return f"{(first - origin) / 1e9:.3f}", f"{(last - origin) / 1e9:.3f}"


def _fps(stamps: list[int]) -> float:
    deltas = [right - left for left, right in zip(stamps, stamps[1:], strict=False) if right > left]
    if not deltas:
        return 30.0
    deltas.sort()
    median = deltas[len(deltas) // 2]
    if median <= 0:
        return 30.0
    return 1e9 / median


def _rgb_rows(dataset: Path) -> list[dict[str, str]]:
    path = dataset / "rgb_timestamps.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _frame_count(dataset: Path) -> int:
    rows = _rgb_rows(dataset)
    if not rows:
        raise FileNotFoundError(f"No RGB timestamps in {dataset}")
    return max(int(row["index"]) for row in rows) + 1


if __name__ == "__main__":
    raise SystemExit(main())
