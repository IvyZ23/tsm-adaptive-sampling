#!/usr/bin/env bash
# Run the fixed-rate baseline on every recorded clip at several strides, then evaluate.
# Usage: ./run_baselines.sh [device] [threads] [strides...]
#   ./run_baselines.sh                 # cpu, 4 threads, strides 1 2 3 4
#   ./run_baselines.sh mps 4 1 2
set -euo pipefail
cd "$(dirname "$0")"
DEVICE=${1:-cpu}
THREADS=${2:-4}
shift $(( $# > 2 ? 2 : $# )) || true
STRIDES=${*:-1 2 3 4}

shopt -s nullglob
clips=(../clips/*.mp4)
if [ ${#clips[@]} -eq 0 ]; then
  echo "No clips in ../clips. Record some with record_clip.py first." >&2
  exit 1
fi

for clip in "${clips[@]}"; do
  for s in $STRIDES; do
    python baseline.py --source "$clip" --stride "$s" --device "$DEVICE" --threads "$THREADS" --no-display | tail -3
  done
done
python evaluate.py
