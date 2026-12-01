# Adaptive frame sampling extension

Extension of the TSM online gesture demo (`../online_demo`). Everything here
runs with plain PyTorch on a laptop CPU (or Apple `mps`); no TVM/CUDA needed.

## Setup
```bash
conda create -n tsm python=3.11 -y && conda activate tsm
pip install torch torchvision opencv-python pillow numpy psutil
```
Pretrained Jester weights download automatically into `weights/` on first run.

Recording test clips: see [RECORDING.md](RECORDING.md).

## Layout
- `code/tsm_common.py` – model loading, preprocessing, output smoothing (shared by all methods)
- `code/baseline.py` – Phase 1: fixed-rate baseline (`--stride N`)
- `code/motion.py` – downsampled grayscale frame difference
- `code/adaptive.py` – TSM stride follows that motion score (`settings.method=adaptive`)
- `code/run_adaptive.sh` – adaptive on every clip, then `evaluate.py` over all runs
- `code/record_clip.py` – record a labelled webcam clip into `clips/`
- `code/evaluate.py` – score runs against clip labels, write `results/`
- `code/run_baselines.sh` – run every clip at strides 1–4, then evaluate
- `clips/` – recorded clips (`.mp4`) and their labels (`.json`)
- `results/` – `per_run.csv` and `summary.csv` from `evaluate.py`
- `runs/<run-name>/` – per-run `frames.csv` + `summary.json` (git-ignored)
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

## Phase 2: adaptive sampling
```bash
cd code
./run_adaptive.sh          # cpu, 4 threads, then rescore fixed strides and adaptive together
python adaptive.py --source 0    # live window: label, motion, threshold, stride, grayscale inset
```
Fast stride is 2 while the motion score stays at or above 0.004, and for 0.8 s after it drops. Otherwise the stride is 8. `total_model_time_s` includes the motion check.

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

`evaluate.py` also breaks gestures down by speed, by the pause before the
gesture (short <3.5 s, normal 3.5–8 s, long >8 s) and by gesture class, pooling
single-gesture and mixed clips (`results/by_segment.csv`).

Runs are grouped by method (`fixed_strideN`, or `settings.method` for later
adaptive runs), device and the clip's `--pattern` tag.
