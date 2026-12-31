#!/usr/bin/env bash
# servol_rt response test. Read-only unless --move or --go-start is given.
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
if [[ -f "$HOME/cobot2_ws/install/setup.bash" ]]; then
  source "$HOME/cobot2_ws/install/setup.bash"
fi
export PYTHONDONTWRITEBYTECODE=1
exec python3 tools/servol_test.py --method rt "$@"
