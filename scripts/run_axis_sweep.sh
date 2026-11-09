#!/bin/sh
# One-axis motion sweep: which camera motion is hardest for each descriptor?
#
#   sh scripts/run_axis_sweep.sh [frames per recording] [bag ...]
#
# Needs: .venv, data/<bag>.db3. Defaults to 30 frames and every bag in data/.
# Extracts go to out/source/<bag>/ unless they already exist there. Set
# EXTRACTS=dataset to read older extracts from dataset/<bag>/ instead.
# Writes out/simulation/axis_sweep/<bag>/<motion>/ (about 0.7 GB per bag, scores in
# each batch's features/simulator/) and the study in out/feature/axis_sweep/.
# The study covers every bag already under out/simulation/axis_sweep/.
# Scoring runs 8 processes; expect 25-40 minutes on a laptop for every bag.
# features.study writes its own one-axis study to out/feature/axis/.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

COUNT=${1:-30}
[ $# -gt 0 ] && shift
BAGS=${*:-$(basename -s .db3 data/*.db3)}

EXTRACTS=${EXTRACTS:-out/source}
SWEEP=out/simulation/axis_sweep
OUT=out/feature/axis_sweep

PY=".venv/bin/python"
export PYTHONPATH="$ROOT/src"

for bag in $BAGS; do
  if [ ! -f "$EXTRACTS/$bag/rgb_timestamps.csv" ]; then
    echo "extract $bag"
    "$PY" -m extract_bag "data/$bag.db3" --output "$EXTRACTS/$bag"
  fi
  echo "sweep $bag ($COUNT frames)"
  # Old scores would be reused by features.transport, so rebuild the bag from scratch.
  rm -rf "$SWEEP/$bag"
  "$PY" -m simulate.sweep "$EXTRACTS/$bag" --out "$SWEEP/$bag" --count "$COUNT"
done

"$PY" -m features.transport "$SWEEP" --output "$OUT" --jobs 8
echo "report: $OUT/analysis.md"
