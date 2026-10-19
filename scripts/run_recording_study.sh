#!/bin/sh
# Compare descriptors across recordings that share one commanded motion.
#
#   sh scripts/run_recording_study.sh [frames per recording] [bag ...]
#
# Needs: .venv (scripts/bootstrap_venv.sh) and data/<bag>.db3. Defaults to every
# real frame and every bag in data/. The batches are generated locally with the
# combined motion (xyz 0.05 0.03 0.1 m, rpy 5 10 20 deg), so no imported zip is
# needed. Nothing here is committed: dataset/ is ignored. Scoring is the slow
# step (about 1 s per source frame per core).
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

COUNT=${1:-100000}
[ $# -gt 0 ] && shift
BAGS=${*:-$(basename -s .db3 data/*.db3)}

BATCHES=dataset/recordings
OUT=dataset/recordings/study

PY=".venv/bin/python"
export PYTHONPATH="$ROOT/src"

mkdir -p "$BATCHES"

for bag in $BAGS; do
  if [ ! -f "dataset/$bag/rgb_timestamps.csv" ]; then
    echo "extract $bag"
    "$PY" -m extract_bag "data/$bag.db3"
  fi
  if [ ! -f "$BATCHES/$bag/simulation_ground_truth.json" ]; then
    echo "simulate $bag ($COUNT frames)"
    "$PY" -m simulate.sweep "dataset/$bag" --out "$BATCHES/$bag" --count "$COUNT" --combined
    mv "$BATCHES/$bag/combined" "$BATCHES/$bag.tmp"
    rm -rf "$BATCHES/$bag"
    mv "$BATCHES/$bag.tmp" "$BATCHES/$bag"
  fi
done

# One process per batch. They are independent.
for batch in $BAGS; do
  [ -f "$BATCHES/$batch/simulation_ground_truth.json" ] || continue
  echo "score $batch"
  "$PY" -m features.simulator "$BATCHES/$batch" > "$BATCHES/$batch/score.log" 2>&1 &
done
wait

"$PY" -m features.recordings "$BATCHES" --extracts dataset --output "$OUT"
echo "report: $OUT/analysis.md"
