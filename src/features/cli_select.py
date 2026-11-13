"""Resolve extracted recordings for a module's own command line."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def alias_input(argv: list[str]) -> list[str]:
    """Treat ``--input`` as ``--extracts`` for modules that already use that name."""
    return ["--extracts" if item == "--input" else item for item in argv]


def extract_ids(source: Path) -> list[str]:
    if not source.is_dir():
        return []
    return sorted(
        path.name for path in source.iterdir() if (path / "rgb_timestamps.csv").is_file()
    )


def require_extract(source: Path, recording: str) -> Path:
    dataset = source / recording
    if (dataset / "rgb_timestamps.csv").is_file():
        return dataset
    raise FileNotFoundError(f"No extract at {dataset}. Run: grassvio-extract --bag {recording}")


def selected_extracts(
    given: Path | None,
    bags: list[str] | None,
    run_all: bool,
    source: Path,
) -> list[Path]:
    if run_all and (bags or given is not None):
        raise ValueError("Use either --all or one recording.")
    if given is not None:
        if not (given / "rgb_timestamps.csv").is_file():
            raise FileNotFoundError(f"No RGB timestamps in {given}")
        return [given]
    if run_all:
        names = extract_ids(source)
        if not names:
            raise FileNotFoundError(f"No extracts in {source}")
        return [source / name for name in names]
    if not bags:
        return []
    return [require_extract(source, name) for name in bags]
