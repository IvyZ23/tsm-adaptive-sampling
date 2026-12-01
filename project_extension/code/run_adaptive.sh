#!/usr/bin/env bash
# Run adaptive sampling on every recorded clip, then rescore every run
# (fixed strides already in ../runs plus these adaptive runs) with evaluate.py.
# Usage: ./run_adaptive.sh [device] [threads]
#   ./run_adaptive.sh            # cpu, 4 threads, same as run_baselines.sh
#   ./run_adaptive.sh mps 4
set -euo pipefail
cd "$(dirname "$0")"
DEVICE=${1:-cpu}
THREADS=${2:-4}

shopt -s nullglob
clips=(../clips/*.mp4)
if [ ${#clips[@]} -eq 0 ]; then
  echo "No clips in ../clips. Record some with record_clip.py first." >&2
  exit 1
fi

for clip in "${clips[@]}"; do
  python adaptive.py --source "$clip" --device "$DEVICE" --threads "$THREADS" --no-display | tail -4
done
python evaluate.py
