"""Image-only multiview reconstruction for one GrassVIO recording.

Frame selection, temporal tracks, triangulation, PnP, bundle adjustment, and
adaptive retry follow ``hvsr-uw/grassvio-tools`` at
``060ba9e56c0a0b40c3110431a84036e1846895eb``
(``stitch-map/multiview_sfm.py``, ``sfm_keyframes.py``, ``adaptive_sfm.py``,
``window_motion.py``, ``relocalization.py``, and ``geometry.py``). Depth and
IMU stay outside the pose and bundle fit. One median scale comes from
registered depth at the first camera only.
"""

from channels.sfm.pipeline import Reconstruction, reconstruct_recording

__all__ = ["Reconstruction", "reconstruct_recording"]
