#!/usr/bin/env bash
set -o pipefail

recording="${1:?usage: run_recording.sh RECORDING [DURATION_S] [SPEED]}"
duration_s="${2:-25}"
speed="${3:-1.0}"

source /opt/ros/humble/setup.bash
source /opt/openvins_ws/install/setup.bash
export PYTHONPATH="/workspace/grassvio/src:/workspace/grassvio${PYTHONPATH:+:${PYTHONPATH}}"

dataset="/workspace/grassvio/out/openvins/${recording}"
analysis="/workspace/grassvio/out/analysis/openvins/${recording}"
mkdir -p "${analysis}/logs" "${analysis}/runtime"

cleanup() {
    if [[ -n "${launch_pid:-}" ]] && kill -0 "${launch_pid}" 2>/dev/null; then
        kill -INT "${launch_pid}" 2>/dev/null || true
        sleep 2
        kill -TERM "${launch_pid}" 2>/dev/null || true
        wait "${launch_pid}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

ros2 launch ov_msckf subscribe.launch.py \
    config_path:="${dataset}/config/estimator_config.yaml" \
    use_stereo:=false \
    max_cameras:=1 \
    >"${analysis}/logs/run_subscribe_msckf.log" 2>&1 &
launch_pid=$!

python3 -m scripts.analysis.openvins.record \
    "${dataset}" \
    --out "${analysis}/runtime" \
    --duration-s "${duration_s}" \
    >"${analysis}/logs/record.log" 2>&1 &
record_pid=$!

sleep 4
python3 -m scripts.analysis.openvins.replay \
    "${dataset}" \
    --path-root /workspace/grassvio \
    --speed "${speed}" \
    --subscriber-wait-s 4 \
    --linger-s 1 \
    >"${analysis}/logs/replay.log" 2>&1
replay_code=$?

wait "${record_pid}"
record_code=$?

echo "replay_code=${replay_code} record_code=${record_code}"
echo "--- record.log ---"
cat "${analysis}/logs/record.log"
echo "--- replay.log ---"
tail -40 "${analysis}/logs/replay.log"
echo "--- OpenVINS log ---"
tail -30 "${analysis}/logs/run_subscribe_msckf.log"

if [[ "${replay_code}" -ne 0 ]]; then
    exit "${replay_code}"
fi
exit "${record_code}"
