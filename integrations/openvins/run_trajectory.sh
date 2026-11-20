#!/usr/bin/env bash

DATASET=${1:?usage: run_trajectory.sh OPENVINS_DATASET [SPEED] [DURATION_S]}
SPEED=${2:-0.5}
DURATION_S=${3:-35}
RECORDING=$(basename "$DATASET")
RUN_ROOT="/workspace/grassvio/out/analysis/openvins/$RECORDING"
LOG_DIR="$RUN_ROOT/logs"
CONFIG="$DATASET/config/estimator_config.yaml"

source /opt/ros/humble/setup.bash
source /opt/openvins_ws/install/setup.bash
export PYTHONPATH="/workspace/grassvio/src:${PYTHONPATH:-}"

mkdir -p "$LOG_DIR" "$RUN_ROOT/runtime"

OV_PID=""
REC_PID=""

stop_process() {
  local process_id=$1
  if [ -z "$process_id" ] || ! kill -0 "$process_id" 2>/dev/null; then
    return
  fi
  kill -INT "$process_id" 2>/dev/null || true
  for _ in $(seq 1 30); do
    if ! kill -0 "$process_id" 2>/dev/null; then
      return
    fi
    sleep 0.1
  done
  kill -TERM "$process_id" 2>/dev/null || true
}

cleanup() {
  if [ -n "$REC_PID" ]; then
    stop_process "$REC_PID"
    wait "$REC_PID" 2>/dev/null || true
  fi
  if [ -n "$OV_PID" ]; then
    kill -INT "$OV_PID" 2>/dev/null || true
    sleep 1
    pkill -TERM -x run_subscribe_m 2>/dev/null || true
    pkill -TERM -f "^/usr/bin/python3 /opt/ros/humble/bin/ros2 launch ov_msckf" 2>/dev/null || true
  fi
}
trap cleanup EXIT

setsid ros2 launch ov_msckf subscribe.launch.py \
  config_path:="$CONFIG" \
  use_stereo:=false \
  max_cameras:=1 \
  >"$LOG_DIR/run_subscribe_msckf.log" 2>&1 &
OV_PID=$!

sleep 3
python3 -m scripts.analysis.openvins.record "$DATASET" \
  --out "$RUN_ROOT/runtime" \
  --duration-s "$DURATION_S" \
  >"$LOG_DIR/record.log" 2>&1 &
REC_PID=$!

sleep 2
python3 -m scripts.analysis.openvins.replay "$DATASET" \
  --speed "$SPEED" \
  --subscriber-wait-s 3 \
  --linger-s 2 \
  >"$LOG_DIR/replay.log" 2>&1
REPLAY_CODE=$?

sleep 2
cleanup
OV_PID=""
REC_PID=""

if [ "$REPLAY_CODE" -ne 0 ]; then
  echo "OpenVINS replay failed; see $LOG_DIR/replay.log" >&2
  exit "$REPLAY_CODE"
fi
if [ ! -s "$RUN_ROOT/runtime/openvins_camera_trajectory.csv" ]; then
  echo "OpenVINS produced no camera trajectory; see $LOG_DIR/run_subscribe_msckf.log" >&2
  exit 1
fi

echo "OpenVINS trajectory: $RUN_ROOT/runtime/openvins_camera_trajectory.csv"
