"""A nonidentity, metric GrassVIO world anchor for small recording fixtures."""

import json
from pathlib import Path

from channels.camera_world import CameraToWorldConverter


def write_world_frame(folder: Path, frame: int, timestamp_ns: int) -> None:
    converter = CameraToWorldConverter([0, 0.6, 0.8], 0.7)
    rotation = converter.rotation_world_from_camera.tolist()
    translation = converter.translation_world_from_camera.tolist()
    (folder / "world_frame.json").write_text(
        json.dumps(
            {
                "format": "grassvio-world-frame-v1",
                "recording": folder.name,
                "reference": {"frame": frame, "timestamp_ns": timestamp_ns},
                "rotation_world_from_camera": rotation,
                "translation_world_from_camera_m": translation,
                "source_to_world": {"rotation": rotation, "translation_m": translation},
            }
        )
    )
