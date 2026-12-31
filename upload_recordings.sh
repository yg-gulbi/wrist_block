#!/usr/bin/env bash
# Copy finished recordings (color, depth, stamps, joints) and their step123 logs to Google Drive.
# Local files stay. Files that are already there are skipped, so it can be run again after an interruption.
set -eo pipefail
cd "$(dirname "$0")"
target="${WRIST_DRIVE:-gdrive:wrist_block_recordings}"
for summary in runs/rgbd-*/summary.json; do
  [[ -f "$summary" ]] || continue
  folder=$(dirname "$summary")
  name=$(basename "$folder")
  echo "UPLOAD | $name -> $target/$name"
  rclone copy "$folder" "$target/$name" --stats 10s --stats-one-line -v 2>&1 | grep -v "Copied (new)" || true
  if [[ -f "$folder/step123_run.txt" ]]; then
    while read -r run; do
      [[ -d "$run" ]] && rclone copy "$run" "$target/$name/$(basename "$run")"
    done < "$folder/step123_run.txt"
  fi
  rclone check "$folder" "$target/$name" --one-way 2>&1 | grep -q "0 differences found" \
    && echo "UPLOAD | $name verified" || { echo "UPLOAD | $name NOT COMPLETE. Run ./upload_recordings.sh again."; exit 1; }
done
