#!/bin/sh
# One-axis motion sweep: which camera motion is hardest for each descriptor?
#
#   sh scripts/run_axis_sweep.sh [frames per recording] [bag ...]
#
# Needs: .venv, data/<bag>.db3. Defaults to 30 frames and every bag in data/.
# Writes dataset/sweep/<bag>/<motion>/ (about 0.7 GB per bag) and the study in
# dataset/sweep/study/. Scoring runs 8 processes; expect 25-40 minutes on a laptop.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

COUNT=${1:-30}
[ $# -gt 0 ] && shift
BAGS=${*:-$(basename -s .db3 data/*.db3)}

PY=".venv/bin/python"
export PYTHONPATH="$ROOT/src"

for bag in $BAGS; do
  if [ ! -f "dataset/$bag/rgb_timestamps.csv" ]; then
    echo "extract $bag"
    "$PY" -m extract_bag "data/$bag.db3"
  fi
  echo "sweep $bag ($COUNT frames)"
  "$PY" -m simulate.sweep "dataset/$bag" --out "dataset/sweep/$bag" --count "$COUNT"
done

"$PY" -m features.transport dataset/sweep --output dataset/sweep/study --jobs 8
echo "report: dataset/sweep/study/analysis.md"
