"""Generate simulated planar grass frames with known 6-DoF ground truth."""

from .camera import COLOR, DEPTH, DEPTH_SCALE, Intrinsics
from .generate import PosePair, load_rgb_frame
from .imu import ImuSample, ImuSegment, synthesize_imu
from .render import depth_planar, plane_depth_m, warp_coverage_mask, warp_planar

__all__ = [
    "COLOR",
    "DEPTH",
    "DEPTH_SCALE",
    "ImuSample",
    "ImuSegment",
    "Intrinsics",
    "PosePair",
    "depth_planar",
    "load_rgb_frame",
    "plane_depth_m",
    "synthesize_imu",
    "warp_coverage_mask",
    "warp_planar",
]
