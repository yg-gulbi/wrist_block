#!/usr/bin/env bash
# Run step123.sh with the same options and record color and depth meanwhile.
# The recording itself never moves the robot. step123.sh does if its options say so.
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
export PYTHONDONTWRITEBYTECODE=1
out="runs/rgbd-$(date +%Y%m%d-%H%M%S)"
setsid python3 tools/rgbd_record.py "$out" &
recorder=$!
trap : INT                       # Ctrl-C ends step123.sh. The recording is then closed below.
finish() { kill -TERM "$recorder" 2>/dev/null || true; while kill -0 "$recorder" 2>/dev/null; do wait "$recorder" || true; done; }
trap finish EXIT
sleep 1
kill -0 "$recorder" || { echo "Recording did not start. step123.sh not started."; exit 1; }
before=$(ls -d runs/step123-* 2>/dev/null | sort || true)
code=0
./step123.sh "$@" || code=$?
comm -13 <(echo "$before") <(ls -d runs/step123-* 2>/dev/null | sort || true) > "$out/step123_run.txt" || true
trap - EXIT
finish
trap - INT                       # From here Ctrl-C only ends the upload. The local files stay.
if command -v rclone >/dev/null; then
  ./upload_recordings.sh || echo "Upload not finished. The recording is safe in $out. Run ./upload_recordings.sh later."
fi
exit "$code"
