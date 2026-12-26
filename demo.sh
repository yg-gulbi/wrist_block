#!/usr/bin/env bash
# Offline, requires no ROS graph. All output goes to a new run directory.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p runs
out=$(mktemp -d "runs/demo-$(date +%Y%m%d-%H%M%S)-XXXX")
exec > >(tee "$out/demo.log") 2>&1
echo "Run: $PWD/$out"
cmake -S . -B build/offline -DWITH_ROS=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/offline --parallel 4
ctest --test-dir build/offline --output-on-failure
python3 -m unittest discover -s test -p 'test_*.py' -v
python3 test/integration.py --exe build/offline/wrist_replay --out "$out/checks"
python3 tools/report.py --results "$out/checks" --out "$out/report.html"
echo "Report: $PWD/$out/report.html"
python3 test/throw_test.py --exe build/offline/wrist_replay --out "$out/apple"
python3 tools/throw_report.py --results "$out/apple" --out "$out/throw.html"
echo "Apple replay: $PWD/$out/throw.html"
if [[ -n "${M0609_URDF:-}" ]]; then
  for path in "$out"/checks/{center,offset,release}_*/output; do
    echo "Joint check: $path"
    python3 tools/kinematics.py --urdf "$M0609_URDF" --plan "$path/plan.csv" --out "$path/joints.csv"
  done
  for path in "$out"/apple/{pos_throw,neg_throw,pos_drag_model}; do
    echo "TCP and joint check: $path"
    python3 tools/check_workspace.py --urdf "$M0609_URDF" --geometry "$path/geometry.yml" \
      --plan "$path/output/plan.csv" --out "$path/output/joints.csv"
  done
  python3 tools/check_workspace.py --urdf "$M0609_URDF" --geometry config/demo_y.yml --out "$out/workspace.csv"
else
  echo "Set M0609_URDF to check joint angles, speeds and the +Y workspace grid."
fi
