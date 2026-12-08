# Adaptive frame sampling extension

Extension of the TSM online gesture demo (`../online_demo`). Everything here
runs with plain PyTorch on a laptop CPU (or Apple `mps`); no TVM/CUDA needed.

## Setup
```bash
conda create -n tsm python=3.11 -y && conda activate tsm
pip install torch torchvision opencv-python pillow numpy psutil matplotlib
```
Pretrained Jester weights download automatically into `weights/` on first run.

Recording test clips: see [RECORDING.md](RECORDING.md).

## Layout
- `code/tsm_common.py` – model loading, preprocessing, output smoothing (shared by all methods)
- `code/runner.py` – frame loop shared by baseline and adaptive (logging, timing)
- `code/baseline.py` – Phase 1: fixed-rate baseline (`--stride N`)
- `code/adaptive.py` – Phase 2: motion-aware sampling (threshold, active/idle stride, hold)
- `code/motion_stats.py` – motion scores of the clips, for choosing thresholds
- `code/sweep.py` – run a grid of settings over a set of clips, score and rank them
- `code/timing.py` – Stage 3: strides vs final adaptive settings, alternated, repeated, medians
- `code/plot.py` – figures for the report (`figures/`)
- `code/demo_split.py` – live split-screen demo: original (stride 2) vs adaptive on the same webcam feed
- `code/record_clip.py` – record a labelled webcam clip into `clips/`
- `code/evaluate.py` – score runs against clip labels, write `results/`
- `code/run_baselines.sh` – run every clip at strides 1–4, then evaluate
- `clips/` – recorded clips (`.mp4`) and their labels (`.json`)
- `results/` – `per_run.csv` and `summary.csv` from `evaluate.py`
- `runs/<run-name>/` – per-run `frames.csv` + `summary.json` (git-ignored)
- `runs_sweep/`, `results_sweep/` – tuning runs and their scores
- `weights/` – downloaded checkpoint (git-ignored)

## Phase 1: baseline
```bash
cd code
python baseline.py --source 0 --stride 2      # live webcam demo, original rate

# 1. record labelled clips (SPACE marks gesture start/end, Q saves, X discards)
python record_clip.py --gesture "Swiping Left" --pattern fast    # one gesture, repeated
python record_clip.py --gesture "No gesture" --pattern idle
python record_clip.py --list-presets                             # mixed-gesture scripts
python record_clip.py --preset mixed_speeds                      # on-screen prompts tell you what to do

# 2. run fixed-rate baselines on every clip and evaluate
./run_baselines.sh                 # cpu, 4 threads, strides 1 2 3 4
./run_baselines.sh mps 4 1 2       # or: device, threads, strides
```
Use the same `--threads` and `--device` for every run you want to compare.

### Metrics (`evaluate.py`)
Scored on the smoothed prediction the demo displays. A gesture counts as
detected if the correct class appears between its start and its end plus
`--tolerance` (default 1 s, because smoothing lags).

| column | meaning |
|---|---|
| detect | fraction of gesture segments detected |
| lat_s | seconds from gesture start to first correct prediction |
| seg_acc | fraction of in-gesture frames showing the right class |
| mis/seg | wrong-gesture predictions starting during a gesture, per segment |
| fp/min | gesture predictions starting during background, per minute |
| inf_frac | inference calls / frames |
| inf_ms, model_s, cpu% | mean inference time, total model time, avg CPU (100% = 1 core) |
| compute_s | model time + motion-check time (adaptive overhead included) |

`evaluate.py` also breaks gestures down by speed, by the pause before the
gesture (short <3.5 s, normal 3.5–8 s, long >8 s) and by gesture class, pooling
single-gesture and mixed clips (`results/by_segment.csv`).

Runs are grouped by method (`fixed_strideN`, or `settings.method` for later
adaptive runs), device and the clip's `--pattern` tag.

## Phase 2: adaptive sampling

Each frame gets a motion score (mean absolute difference of 64x64 grayscale
centre crops of consecutive frames, 0–255). Motion at or above `--threshold`
makes the sampler ACTIVE for `--hold` seconds, running the model every
`--active-stride` frames; otherwise it is IDLE and runs every `--idle-stride`
frames. Same model and weights, no retraining. Decisions use frame counts, so
results on a clip are identical on every computer.

Tuning set: Jenna's and Jing's clips. Report set: Ivy's clips (including
`busy`), used only once the settings are frozen.

```bash
cd code
python adaptive.py --source 0                  # live demo with motion / ACTIVE overlay
python motion_stats.py                         # motion levels of the tuning clips
python sweep.py --jobs 2                       # 24-setting grid on the tuning set, ranked
python sweep.py --thresholds 1.5 --idle-strides 6 --holds 1 --burst     # try an extra
python sweep.py --recorder ivy --thresholds 1.5 --idle-strides 6 --holds 1 \
    --out-dir ../runs_report --results ../results_report               # frozen setting, report set
```
`sweep.py` skips finished runs, so Ctrl+C and rerunning the same command
continues where it stopped.

## Stage 3: timing and figures
```bash
cd code
# final settings from the sweep; Ivy's clips, strides 1 and 2, 3 repeats, alternated (~35 min, laptop idle)
python timing.py --adaptive adaptive_t1.5_a1_i6_h1 adaptive_t2_a2_i8_h1
python timing.py --adaptive ... --dry-run          # show the run order first

python plot.py tradeoff ../results_sweep --highlight adaptive_t1.5_a1_i6_h1
python plot.py patterns ../results_report --methods fixed_stride1 fixed_stride2 adaptive_t1.5_a1_i6_h1
python plot.py timeline ../runs_report/<an adaptive run> --start 0 --end 40
python plot.py timing ../results_timing
```
Timing numbers are only comparable within one laptop; report savings relative
to `fixed_stride2` (the original demo). Accuracy from `results_timing/accuracy/`
is identical to the report-set run (the script checks repeats match).

## Live demo
```bash
cd code
python demo_split.py                         # webcam: original vs adaptive side by side
python demo_split.py --source ../clips/ivy_busy_20261129-115458.mp4 --loop      # replay a clip
python demo_split.py --source ../clips/a.mp4 ../clips/b.mp4 ../clips/c.mp4 --loop   # several clips in order, repeated
python demo_split.py --source ../clips/<clip>.mp4 --no-display --save ../demo.mp4  # backup video
```
Keys: `q` quit, `r` reset counters, `space` pause, `t` threshold slider.
