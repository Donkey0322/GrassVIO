"""Add closer keyframes around views the coarse reconstruction left out.

Ported from ``hvsr-uw/grassvio-tools`` ``stitch-map/adaptive_sfm.py`` at
``060ba9e56c0a0b40c3110431a84036e1846895eb``. The denser window is a different
setting, not evidence that the original stride handled the same motion.
"""

from __future__ import annotations


def densify_gaps(selected: list[int], missing: set[int], step: int = 5) -> list[int]:
    """Insert ``step`` frames around each missing view and keep the original set."""
    if step < 1:
        raise ValueError("positive frame step required")
    ordered = sorted(set(selected))
    dense = set(ordered)
    for index, frame in enumerate(ordered):
        if frame in missing:
            start = ordered[max(index - 1, 0)]
            stop = ordered[min(index + 1, len(ordered) - 1)]
            dense.update(range(start, stop + 1, step))
    return sorted(dense)
