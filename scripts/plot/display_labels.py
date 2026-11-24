"""Public names for figures. Internal search ids stay in analysis tables."""

from __future__ import annotations

from typing import Any

PUBLIC_LABELS = {
    "ground-truth": "Ground truth",
    "ground truth": "Ground truth",
    "unfiltered": "RGB-D VO (unfiltered)",
    "searched": "RGB-D VO (reliability filtered)",
    "frozen": "Reliability filtered (baseline)",
    "guard": "Reliability filtered (with fallback)",
    "operating": "Reliability filtered (current)",
    "fitted-imu": "IMU (RGB-D fitted)",
}


def public_label(role: str) -> str:
    """Return the figure text for a curve role."""
    try:
        return PUBLIC_LABELS[role]
    except KeyError as exc:
        raise KeyError(f"no public label for {role!r}") from exc


def visible_text(figure: Any) -> list[str]:
    """Collect titles, axis labels, legends, and figure notes."""
    texts: list[str] = []
    suptitle = getattr(figure, "_suptitle", None)
    if suptitle is not None:
        texts.append(str(suptitle.get_text()))
    for axis in figure.axes:
        texts.append(str(axis.get_title()))
        texts.append(str(axis.get_xlabel()))
        texts.append(str(axis.get_ylabel()))
        legend = axis.get_legend()
        if legend is not None:
            texts.extend(str(item.get_text()) for item in legend.get_texts())
    texts.extend(str(item.get_text()) for item in figure.texts)
    for legend in getattr(figure, "legends", []):
        texts.extend(str(item.get_text()) for item in legend.get_texts())
    return [text for text in texts if text]


def require_public(figure: Any) -> None:
    """Reject a figure whose visible text names an internal search id."""
    for text in visible_text(figure):
        if "sobol" in text.lower():
            raise ValueError(f"public figure text contains an internal search id: {text}")
