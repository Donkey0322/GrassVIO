"""Serve a local, offline visualization for one analyzed recording."""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import webbrowser
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from extract.repo import repo_root
from scripts.visualization.data import (
    VisualizationDataError,
    build_session,
    prepare_browser_video,
    resolve_paths,
)

STATIC_ROOT = Path(__file__).with_name("static")
CHUNK_SIZE = 1024 * 1024
RANGE_PATTERN = re.compile(r"^bytes=(\d*)-(\d*)$")


def parse_byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Parse a single HTTP byte range, returning inclusive start and end offsets."""
    if not header:
        return None
    match = RANGE_PATTERN.fullmatch(header.strip())
    if match is None:
        raise ValueError("only one bytes range is supported")
    start_text, end_text = match.groups()
    if start_text == "" and end_text == "":
        raise ValueError("empty byte range")
    if start_text == "":
        suffix_length = int(end_text)
        if suffix_length <= 0 or size <= 0:
            raise ValueError("invalid suffix byte range")
        return max(0, size - suffix_length), size - 1
    start = int(start_text)
    end = size - 1 if end_text == "" else min(int(end_text), size - 1)
    if start >= size or end < start:
        raise ValueError("byte range is outside the file")
    return start, end


def _handler_class(
    session_bytes: bytes,
    video_path: Path,
) -> type[BaseHTTPRequestHandler]:
    class VisualizationHandler(BaseHTTPRequestHandler):
        server_version = "GrassVIVisualizer/1.0"

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            *,
            status: HTTPStatus = HTTPStatus.OK,
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_json(self) -> None:
            self._send_bytes(session_bytes, "application/json; charset=utf-8")

        def _send_static(self, request_path: str) -> None:
            relative = unquote(request_path.removeprefix("/static/"))
            target = (STATIC_ROOT / relative).resolve()
            static_root = STATIC_ROOT.resolve()
            if not target.is_relative_to(static_root) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            content_types = {
                ".css": "text/css; charset=utf-8",
                ".js": "text/javascript; charset=utf-8",
                ".svg": "image/svg+xml",
                ".png": "image/png",
                ".ico": "image/x-icon",
            }
            content_type = content_types.get(target.suffix.lower(), "application/octet-stream")
            self._send_bytes(target.read_bytes(), content_type, cache_control="no-cache")

        def _send_index(self) -> None:
            index = STATIC_ROOT / "index.html"
            if not index.is_file():
                self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "index.html is missing")
                return
            self._send_bytes(
                index.read_bytes(),
                "text/html; charset=utf-8",
                cache_control="no-cache",
            )

        def _send_video(self, *, include_body: bool) -> None:
            size = video_path.stat().st_size
            try:
                byte_range = parse_byte_range(self.headers.get("Range"), size)
            except ValueError:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if byte_range is None:
                start, end = 0, size - 1
                status = HTTPStatus.OK
            else:
                start, end = byte_range
                status = HTTPStatus.PARTIAL_CONTENT
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            if not include_body:
                return
            with video_path.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining:
                    chunk = handle.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    remaining -= len(chunk)

        def do_HEAD(self) -> None:
            path = urlsplit(self.path).path
            if path == "/media":
                self._send_video(include_body=False)
            elif path in {"/", "/index.html"}:
                self._send_index()
            elif path == "/api/session":
                self._send_json()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in {"/", "/index.html"}:
                self._send_index()
            elif path == "/api/session":
                self._send_json()
            elif path == "/media":
                self._send_video(include_body=True)
            elif path.startswith("/static/"):
                self._send_static(path)
            elif path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    return VisualizationHandler


def parse_args(argv: list[str]) -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=root / "dataset" / "20261119_074200",
        help="Extracted/analyzed recording directory",
    )
    parser.add_argument("--tracks", type=Path, help="Merged drift_axes_openvins.csv")
    parser.add_argument("--preview", type=Path, help="Preview MP4")
    parser.add_argument(
        "--openvins",
        type=Path,
        help="OpenVINS camera trajectory CSV used to derive relative rotation",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Print the URL without opening a browser",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        source_paths = resolve_paths(
            args.dataset,
            tracks=args.tracks,
            preview=args.preview,
            openvins=args.openvins,
        )
        prepared_preview = prepare_browser_video(
            source_paths.preview,
            source_paths.dataset.name,
        )
        paths = replace(source_paths, preview=prepared_preview.path)
        session = build_session(paths)
    except VisualizationDataError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    session_bytes = json.dumps(
        session,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    server = ThreadingHTTPServer(
        (args.host, args.port),
        _handler_class(session_bytes, paths.preview),
    )
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    timing = session["timing"]
    video = session["video"]
    notices = session["notices"]
    print(f"recording: {session['recording']}")
    print(f"samples: {timing['samples']}  duration: {timing['end_s']:.3f} s")
    print(f"preview: {paths.preview}")
    if prepared_preview.generated:
        print("note: converted the preview to browser-compatible H.264")
    print(
        f"video: {video['frame_count']} frames at {video['fps']:.3f} fps "
        f"({video['width']}x{video['height']})"
    )
    for notice in notices:
        print(f"note: {notice}")
    print(f"serving: {url}")
    print("press Ctrl+C to stop")
    if not args.no_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
