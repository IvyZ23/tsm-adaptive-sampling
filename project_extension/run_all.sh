#!/usr/bin/env bash
# Reproduce the whole project extension from the clips in clips/:
#   1. sweep    24 adaptive settings + fixed strides 1/2/4 on the tuning set (jenna, jing)
#   2. timing   the 3 frozen settings + strides 1/2/4 on the held-out report set (ivy)
#   3. combine  per-laptop timing ratios against stride 2
#   4. plots    redraw every figure in figures/
#   5. demo     render the split-screen demo video into figures/
#
# Usage (from anywhere, with the tsm conda env active):
#   ./project_extension/run_all.sh
#
# Optional environment variables:
#   DEVICE=cpu       cpu or mps (keep cpu if you care about the timing numbers)
#   THREADS=4        PyTorch CPU threads
#   JOBS=2           clips run in parallel during the sweep (the timing step always uses 1)
#   REPEATS=3        timing repeats per method
#   LAPTOP=<name>    label for this machine's timing file (default: short hostname)
#   SKIP_TIMING=1    skip the long timing step (and the plots that need it)
#
# Finished runs are skipped, so if this stops partway, run it again to continue.
set -euo pipefail

cd "$(dirname "$0")/code"

DEVICE=${DEVICE:-cpu}
THREADS=${THREADS:-4}
JOBS=${JOBS:-2}
REPEATS=${REPEATS:-3}
LAPTOP=${LAPTOP:-$(hostname -s 2>/dev/null || echo local)}
SKIP_TIMING=${SKIP_TIMING:-0}

FROZEN=(adaptive_t3_a2_i8_h1 adaptive_t1.5_a2_i8_h1 adaptive_t1.5_a2_i6_h1)

step() { printf '\n==== %s ====\n' "$*"; }

if ! python -c "import torch, cv2, numpy, psutil, matplotlib" 2>/dev/null; then
  echo "Missing packages. From the repository root run:" >&2
  echo "  conda activate tsm && pip install -r project_extension/requirements.txt" >&2
  exit 1
fi

# Download the weights once up front, so parallel sweep runs don't all try at the same time.
python -c "import torch, tsm_common; tsm_common.load_model(torch.device('cpu'))"

SWEEP_ARGS=(
  --recorder jenna jing
  --baseline-strides 1 2 4
  --thresholds 1 1.5 2 3
  --active-strides 1 2
  --idle-strides 4 6 8
  --holds 1
  --reference fixed_stride2
  --device "$DEVICE" --threads "$THREADS"
  --out-dir ../runs_sweep --results ../results_sweep
)

step "1/5  Sweep on the tuning set (jenna, jing)"
python sweep.py --jobs "$JOBS" "${SWEEP_ARGS[@]}"

# sweep.py keeps going when a run fails, so make sure every run finished before going on.
status=$(python sweep.py "${SWEEP_ARGS[@]}" --dry-run | head -1)
total=$(sed -E 's/.* ([0-9]+) runs \(([0-9]+) already done\).*/\1/' <<<"$status")
done_=$(sed -E 's/.* ([0-9]+) runs \(([0-9]+) already done\).*/\2/' <<<"$status")
if [ "$total" != "$done_" ]; then
  echo "Sweep incomplete: $status" >&2
  echo "Some runs failed (see FAILED lines above). Run this script again to retry them." >&2
  exit 1
fi

if [ "$SKIP_TIMING" != "1" ]; then
  step "2/5  Timing on the report set (ivy). Long run: leave the laptop idle and plugged in"
  python timing.py \
    --adaptive "${FROZEN[@]}" \
    --strides 1 2 4 \
    --recorder ivy --repeats "$REPEATS" --device "$DEVICE" --threads "$THREADS"

  step "3/5  Combine timing (this machine saved as timing_summary_${LAPTOP}.csv)"
  cp ../results_timing/timing_summary.csv "../results_timing/timing_summary_${LAPTOP}.csv"
  python combine_timing.py
else
  step "2/5, 3/5  Timing skipped (SKIP_TIMING=1)"
fi

step "4/5  Figures"
python plot.py pick ../results_sweep --reference fixed_stride2 --out pick_results_sweep.png
python plot.py tradeoff ../results_sweep \
  --title "Tuning set: accuracy vs. compute" \
  --highlight "${FROZEN[@]}" \
  --out tradeoff_results_sweep.png

if [ "$SKIP_TIMING" != "1" ]; then
  python plot.py tradeoff ../results_timing/accuracy \
    --title "Report set (held out): accuracy vs. compute" \
    --highlight "${FROZEN[@]}" \
    --out tradeoff_report.png
  python plot.py patterns ../results_timing/accuracy \
    --methods fixed_stride1 fixed_stride2 fixed_stride4 "${FROZEN[@]}" \
    --out patterns_report.png
  python plot.py timeline \
    ../runs_timing/ivy_mixed_steady_20261129-114613__adaptive_t1.5_a2_i8_h1__rep1 \
    --out timeline_report.png
  python plot.py timing ../results_timing --out timing.png
  python plot.py timing-combined ../results_timing --out timing_combined.png
fi

step "5/5  Split-screen demo video (original stride 2 vs adaptive, threshold 1.5)"
python demo_split.py \
  --source ../clips/ivy_fast_gestures_b_20261129-115406.mp4 \
           ../clips/jenna_fast_gestures_b_20261130-122629.mp4 \
           ../clips/jing_fast_gestures_b_20261130-222851.mp4 \
  --device "$DEVICE" --threads "$THREADS" \
  --no-display --save ../figures/demo_split_fast_gestures.mp4

step "Done"
echo "Ranking:          project_extension/results_sweep/ranking.txt"
[ "$SKIP_TIMING" != "1" ] && echo "Timing:           project_extension/results_timing/timing_combined.csv"
echo "Figures and demo: project_extension/figures/"
