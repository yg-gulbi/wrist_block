#!/usr/bin/env bash
# Read-only unless --return-home or --move-from-home is explicitly selected.
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
if [[ -f "$HOME/cobot2_ws/install/setup.bash" ]]; then
  source "$HOME/cobot2_ws/install/setup.bash"
fi
export PYTHONDONTWRITEBYTECODE=1
exec python3 tools/start_y.py "$@"
