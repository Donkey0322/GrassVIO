"""Fit Julius visual-inertial alignment and write the shared color-frame table.

The fit lives in ``imu.aligned_motion``. ``carried_motion_comparison`` and
``features.loop_drift`` read the same ``aligned_pairs.csv``. IMU relative
poses are already in the RGB camera frame; the extrinsic is applied once.

    .venv/bin/python scripts/align_imu_to_visual.py \
        --dataset out/source/<recording> \
        --out out/feature/imu_aligned/<recording>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))

from features.errors import FeatureError  # noqa: E402
from imu.aligned_motion import (  # noqa: E402
    ALIGNED_LEGEND,
    center_distance_mm,
    ensure_alignment,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Directory for aligned_pairs.csv. Default: out/feature/imu_aligned/<recording>",
    )
    args = parser.parse_args()
    try:
        table = ensure_alignment(args.dataset, args.out)
    except FeatureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    visual_index: list[int] = []
    visual_mm: list[float] = []
    imu_index: list[int] = []
    imu_mm: list[float] = []
    for pair in table.pairs:
        if pair.visual_rotation is not None and pair.visual_translation is not None:
            visual_index.append(pair.frame_a)
            visual_mm.append(
                center_distance_mm(pair.visual_rotation, pair.visual_translation)
            )
        if pair.imu_rotation is not None and pair.imu_translation is not None:
            imu_index.append(pair.frame_a)
            imu_mm.append(center_distance_mm(pair.imu_rotation, pair.imu_translation))
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.plot(visual_index, visual_mm, "s-", ms=3, label="SIFT RGB-D")
    axis.plot(imu_index, imu_mm, "o-", ms=3, label=ALIGNED_LEGEND)
    axis.set_xlabel("source frame")
    axis.set_ylabel("camera-center displacement (mm)")
    axis.legend(fontsize=8)
    axis.set_title(args.dataset.name)
    fig.tight_layout()
    output = table.directory / "alignment_steps.png"
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")
    print(f"wrote {table.directory / 'aligned_pairs.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
