"""Repository root shared by extraction and analysis."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Directory that contains pyproject.toml."""
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError("Cannot find the GrassVIO repository root (pyproject.toml)")
