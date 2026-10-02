#!/bin/sh
# Create .venv, install Python packages, and put ffmpeg on the venv PATH.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
python3 -m venv "$root/.venv"
"$root/.venv/bin/pip" install --upgrade pip
"$root/.venv/bin/pip" install -r "$root/requirements-dev.txt"
VENV_BIN="$root/.venv/bin" "$root/.venv/bin/python" -c '
import os
from pathlib import Path
import imageio_ffmpeg

src = Path(imageio_ffmpeg.get_ffmpeg_exe())
dest = Path(os.environ["VENV_BIN"]) / "ffmpeg"
if dest.is_symlink() or dest.exists():
    dest.unlink()
dest.symlink_to(src)
print(f"{dest} -> {src}")
'
