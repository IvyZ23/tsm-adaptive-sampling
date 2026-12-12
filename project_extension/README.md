# Adaptive frame sampling for the TSM online gesture demo

This folder extends the [TSM online hand-gesture demo](../online_demo/README.md). Training, pretrained checkpoints, and the original Jetson demo are documented in the [TSM repository README](../README.md) ([MIT HAN Lab / temporal-shift-module](https://github.com/mit-han-lab/temporal-shift-module) · [paper](https://arxiv.org/abs/1811.08383) · [project page](https://hanlab18.mit.edu/projects/tsm/)).

```
@inproceedings{lin2019tsm,
  title={TSM: Temporal Shift Module for Efficient Video Understanding},
  author={Lin, Ji and Gan, Chuang and Han, Song},
  booktitle={Proceedings of the IEEE International Conference on Computer Vision},
  year={2019}
}
```

The online demo uses a MobileNetV2 backbone with a Temporal Shift Module, trained on the [Jester](https://developer.qualcomm.com/software/ai-datasets/jester) gesture set. The released demo runs that model on **every 2nd frame** whether or not anyone is moving. Most of a webcam session is still, so those inference calls do not change the prediction.

This extension keeps that model, those weights, and the same preprocessing and smoothing. It only changes **which frames** are sent to the model:

| Method | Script | What it does |
|---|---|---|
| Original TSM demo | `baseline.py --stride 2` | Inference on every 2nd frame |
| Fixed stride *N* | `baseline.py --stride N` | Inference on every *N*th frame |
| Adaptive sampling | `adaptive.py` | Cheap motion check, then a short stride while the scene is moving and a long stride while it is still |

## Setup

From the repository root:

```bash
conda create -n tsm python=3.11 -y
conda activate tsm
pip install -r project_extension/requirements.txt
```

The Jester checkpoint downloads into `project_extension/weights/` on the first run.

On a Mac, allow camera access for the terminal or Cursor (System Settings → Privacy & Security → Camera), then restart the app. Press `q` to close a preview window.

## Run everything

To reproduce the whole extension from the clips in this repo, run this from the repository root with the `tsm` environment active:

```bash
./project_extension/run_all.sh
```

On a recent MacBook a full run takes about 1.5 to 2.5 hours: about an hour for the sweep, about 30 minutes for the timing, and a few minutes for the figures and the demo video. `SKIP_TIMING=1` skips the timing and saves about 30 minutes, but then the report-set figures are not drawn.

The script runs the steps in [Reproduce the sweep, the timing, and the figures](#reproduce-the-sweep-the-timing-and-the-figures) in order:

1. The 24-setting sweep plus strides 1, 2, and 4 on the tuning set. Writes `runs_sweep/` and `results_sweep/`.
2. Timing of the three frozen settings plus strides 1, 2, and 4 on the held-out report set. Writes `runs_timing/` and `results_timing/`. This step takes about 30 minutes. Leave the laptop idle and plugged in so the timing numbers are not skewed.
3. `combine_timing.py`. This laptop's timing file is saved as `results_timing/timing_summary_<hostname>.csv`.
4. Every figure, redrawn into `figures/`. This overwrites the figures that come with the repo.
5. The split-screen demo video, `figures/demo_split_fast_gestures.mp4`. It plays the three `fast_gestures_b` clips, one per person, with the original stride-2 demo on the left and adaptive sampling (threshold 1.5) on the right.

Accuracy results should be close to the Results section on any machine. Compute results depend on the laptop. The compute numbers in Results are the mean over three laptops, and one run of this script times only the laptop it runs on. To get the three-laptop mean, run the timing on each laptop with a different `LAPTOP=` name, copy every `timing_summary_<name>.csv` into one `results_timing/` folder, and run `python combine_timing.py` and the `timing-combined` plot again.

Finished runs are skipped. If the script stops partway, run it again and it continues where it stopped. You can change the settings with environment variables:

```bash
SKIP_TIMING=1 ./project_extension/run_all.sh        # sweep and tuning-set figures only
JOBS=4 THREADS=4 ./project_extension/run_all.sh     # more clips in parallel during the sweep
LAPTOP=mymac ./project_extension/run_all.sh         # label for this laptop's timing file
```

`DEVICE` (`cpu` or `mps`, default `cpu`) and `REPEATS` (timing repeats, default 3) work the same way.

## Commands

Every command below assumes you are in `project_extension/code`.

### What each script does

| Script | What it does |
|---|---|
| `baseline.py` | Runs the TSM model on one webcam or one video, every `--stride` frames. Stride 2 is the original demo. |
| `adaptive.py` | Same model. A motion check decides a short stride while the scene is moving and a long stride while it is still. |
| `demo_split.py` | Live side-by-side demo: the original stride-2 demo on the left, adaptive sampling on the right. For showing, not for measuring. |
| `record_clip.py` | Records a labelled webcam clip: one `.mp4` and one `.json`. |
| `run_baselines.sh` | Runs `baseline.py` on every `.mp4` sitting directly in `clips/`, then scores them. |
| `sweep.py` | Runs a grid of strides and adaptive settings on a chosen set of clips, then ranks the settings. |
| `motion_stats.py` | Measures motion on labelled clips and does not run the model. Use it to pick `--threshold`. |
| `evaluate.py` | Scores run folders against the gesture intervals in each clip's `.json`. |
| `timing.py` | Repeats frozen settings on the same clips and records compute time. |
| `combine_timing.py` | Averages per-laptop timing ratios against stride 2. |
| `plot.py` | Draws the figures in `figures/`. |

`baseline.py` and `adaptive.py` take **one** input. A folder of people is handled by `sweep.py --clips` or by the shell loop in the sections below.

### What the flags mean

#### Where the video comes from

`--source` is the input to `baseline.py` and `adaptive.py`.

| Flag | Meaning |
|---|---|
| `--source 0` | Open **webcam 0** and run live. The number is the camera index. This does not read `clips/`, and it does not run anyone's recordings. |
| `--source 1` | The next camera, if the machine has one. |
| `--source ../clips/person_c/person_c_mixed_steady_20261207-120000.mp4` | That one file. |

Press `q` to close the preview.

#### Which person, and which folder

Recording and batch runs use different flags.

| Flag | Scripts | Meaning |
|---|---|---|
| `--recorder person_c` | `record_clip.py` | Name stored in the filename and in the `.json`. This alone does not choose a folder. |
| `--out-dir ../clips/person_c` | `record_clip.py` | Folder the `.mp4` and `.json` are written to. Default is `project_extension/clips/`, one shared directory. |
| `--preset mixed_steady` | `record_clip.py` | Built-in gesture script. `--list-presets` prints them. |
| `--gesture "Swiping Left"` | `record_clip.py` | Record one gesture, repeated. `--pattern fast` tags the clip for later grouping. |
| `--script "..."` | `record_clip.py` | Your own sequence. Steps are separated by `;`. |
| `--camera 0` | `record_clip.py` | Which webcam to record from. Default is 0. |
| `--clips ../clips/person_c/*.mp4` | `sweep.py`, `motion_stats.py`, `timing.py` | Exactly these files. This is how you run **one person's folder**. |
| `--clips ../clips/*/*.mp4` | same | Every person's folder under `clips/`. |
| `--recorder person_c` | `sweep.py`, `motion_stats.py`, `timing.py`, `evaluate.py` | Clips whose `.json` says `"recorder": "person_c"`, and that live **directly** in `clips/` (no subfolder). |
| `--pattern fast_gestures` | `sweep.py` | Only clips with that pattern tag. |

Give each person a folder when you record. Analysis then points at that folder, or at all of them:

```text
project_extension/clips/person_c/   person_c's .mp4 + .json pairs
project_extension/clips/person_b/
project_extension/runs/person_c/    logs from person_c's clips (frames.csv, summary.json)
project_extension/results/person_c/ scores for those runs
```

The clips already in this repo sit in the shared `clips/` directory, with the person in the filename (`person_a_...`, `person_b_...`, `person_c_...`). For those, `--recorder person_a` still selects one person. `run_baselines.sh` sees every top-level `clips/*.mp4` and does not look inside `clips/person_c/`.

#### How often the model runs

`baseline.py`:

| Flag | Meaning |
|---|---|
| `--stride 2` | Run the model on every 2nd frame. This is the original TSM demo. |
| `--stride 1` | Every frame. |
| `--stride 4` | Every 4th frame. Any integer works the same way. |

`adaptive.py`. The poster setting is threshold 3, active stride 2, idle stride 8, hold 1 second. A frame whose motion score reaches the threshold makes the sampler **active** for `--hold` seconds; otherwise it is **idle**.

| Flag | Meaning |
|---|---|
| `--threshold 3` | Motion score (0–255) that counts as movement. Mean absolute difference of a 64×64 grayscale centre crop. |
| `--active-stride 2` | While active, run the model every 2nd frame. |
| `--idle-stride 8` | While idle, run the model every 8th frame. `0` means never run while idle. |
| `--hold 1` | Seconds to stay active after the last frame that crossed the threshold. |
| `--burst` | Also run the model on the frame that switches from idle to active. Off in the reported runs. |
| `--reset-after 3` | After this many seconds with no motion, clear the model's shift buffers and the smoothing history. `0` means never. |

A name like `adaptive_t3_a2_i8_h1` is those four numbers: **t**hreshold, **a**ctive stride, **i**dle stride, **h**old. `_burst` and `_r3` are the two optional flags.

#### Device, preview, and where a run is saved

Shared by `baseline.py` and `adaptive.py`. `sweep.py` and `timing.py` pass `--device` and `--threads` through.

| Flag | Meaning |
|---|---|
| `--device cpu` | `cpu` (default) or `mps` (Apple GPU). Use `cpu` when you compare timing. |
| `--threads 4` | PyTorch CPU threads. Keep this fixed across runs you compare. |
| `--no-display` | No preview window. Use this for a folder of clips. |
| `--display` | Force the preview window. |
| `--max-frames 300` | Stop after this many frames. |
| `--run-name NAME` | Folder name under the output directory. Default is built from the clip, the method, and the time. |
| `--out-dir ../runs/person_c` | Where `frames.csv` and `summary.json` go. Default is `project_extension/runs`. |
| `--fix-bgr` | Feed RGB to the model. The original demo feeds BGR; leave this off to match it. |

Each run writes `frames.csv` (one row per frame) and `summary.json` (settings, inference count, model time, CPU).

#### Scoring, grids, and figures

| Flag | Script | Meaning |
|---|---|---|
| `--tolerance 1.0` | `evaluate.py` | Seconds after a gesture ends during which the correct class still counts. Smoothing lags. |
| `--out-dir ../results/person_c` | `evaluate.py` | Where the score CSVs are written. |
| `--baseline-strides 1 2 4` | `sweep.py` | Fixed strides to include in the grid. |
| `--thresholds`, `--active-strides`, `--idle-strides`, `--holds` | `sweep.py` | Every combination of these is one adaptive setting. |
| `--no-adaptive` | `sweep.py` | Only the baseline strides. |
| `--jobs 2` | `sweep.py` | How many clips to run at once. Fine for accuracy. Leave it at 1 for timing. |
| `--reference fixed_stride2` | `sweep.py`, `timing.py`, `plot.py` | The method savings and the pick rule are compared against. |
| `--results ../results/person_c` | `sweep.py` | Score tables for that grid. |
| `--adaptive adaptive_t3_a2_i8_h1` | `timing.py` | Frozen adaptive settings to time, written as method names. |
| `--strides 1 2 4` | `timing.py` | Fixed strides to time alongside them. |
| `--repeats 3` | `timing.py` | How many times each method is repeated. |
| `--dry-run` | `sweep.py`, `timing.py` | Print the run list and do not start it. |

A gesture counts as detected when the correct class appears on the **smoothed** prediction between its start and its end plus `--tolerance`. `evaluate.py` writes:

| File | Contents |
|---|---|
| `per_run.csv` | One row per run |
| `summary.csv` | Grouped by method, device, and clip pattern |
| `segments.csv` | One row per gesture per run |
| `by_segment.csv` | Gestures pooled by speed, by the pause before the gesture, and by class |

| Column | Meaning |
|---|---|
| `detection_rate` | Fraction of gesture segments detected |
| `latency_s_p50` | Median seconds from the marked start to the first correct prediction |
| `seg_frame_acc` | Fraction of in-gesture frames showing the right class |
| `misclass_per_seg` | Wrong-gesture predictions that start during a gesture, per segment |
| `false_pos_per_min` | Gesture predictions that start during background, per minute |
| `inference_fraction` | Inference calls / frames |
| `inference_ms_mean` | Mean time per inference call |
| `model_time_s` | Total model time |
| `compute_time_s` | Model time plus motion-check time |
| `avg_cpu_percent` | Average CPU, where 100% is one core |

An unlabelled video still runs. `evaluate.py` scores a clip only when the `.json` is next to the `.mp4`.

### Live webcam

Original TSM demo, every 2nd frame:

```bash
python baseline.py --source 0 --stride 2
```

Every frame, or every 4th frame:

```bash
python baseline.py --source 0 --stride 1 --device cpu --threads 4
python baseline.py --source 0 --stride 4 --device cpu --threads 4
```

Adaptive sampling, the poster setting. The preview shows the motion score and `ACTIVE` or `idle`:

```bash
python adaptive.py --source 0 \
  --threshold 3 --active-stride 2 --idle-stride 8 --hold 1
```

The other two settings that were carried to the held-out set:

```bash
python adaptive.py --source 0 --threshold 1.5 --active-stride 2 --idle-stride 8 --hold 1
python adaptive.py --source 0 --threshold 1.5 --active-stride 2 --idle-stride 6 --hold 1
```

Optional extras, off in the reported runs:

```bash
python adaptive.py --source 0 --threshold 3 --active-stride 2 --idle-stride 8 --hold 1 --burst
python adaptive.py --source 0 --threshold 3 --active-stride 2 --idle-stride 8 --hold 1 --reset-after 3
```

### Split-screen demo

`demo_split.py` feeds every frame to two lanes that share one network but keep separate shift buffers and smoothing. The left lane is the original demo (fixed stride 2). The right lane is adaptive sampling. The bottom panel shows the running compute saving, how often the two lanes agree, the motion score against the threshold, and which frames each lane ran the model on.

```bash
python demo_split.py                                                   # webcam 0
python demo_split.py --source ../clips/person_a_busy_20261129-115458.mp4 --loop
python demo_split.py --source ../clips/a.mp4 ../clips/b.mp4 --loop      # play in order, repeat
python demo_split.py --source ../clips/person_a_mixed_steady_20261129-114613.mp4 \
  --no-display --save ../demo.mp4                                      # render a video instead
```

Keys: `q` or `Esc` quits, `r` resets the counters, `space` pauses, `t` shows or hides a threshold slider.

The demo defaults to threshold 1.5 (`adaptive_t1.5_a2_i8_h1`), not the selected threshold 3. On the report set, threshold 1.5 had no false gestures (threshold 3 had 0.81 per minute) and cost 0.60× compute instead of 0.53×. Pass `--threshold 3` to show the selected setting. `--stride`, `--active-stride`, `--idle-stride`, `--hold`, `--device`, and `--threads` mean the same as in `baseline.py` and `adaptive.py`.

The demo writes nothing to `runs/`. Both lanes share one CPU, so the compute numbers on screen are not comparable to `timing.py`; quote the Results section below instead.

### Record into one person's folder

Camera position, the gestures, and the SPACE-bar timing are in **[RECORDING.md](RECORDING.md)**. `SPACE` marks the start and end of a gesture, `x` discards the take, `q` stops early and saves.

```bash
python record_clip.py --list-presets

python record_clip.py --recorder person_c --preset mixed_steady --out-dir ../clips/person_c
python record_clip.py --recorder person_c --preset short_waits --out-dir ../clips/person_c
python record_clip.py --recorder person_c --preset fast_gestures --out-dir ../clips/person_c
python record_clip.py --recorder person_c --preset mixed_steady_b --out-dir ../clips/person_c
python record_clip.py --recorder person_c --preset short_waits_b --out-dir ../clips/person_c
python record_clip.py --recorder person_c --preset fast_gestures_b --out-dir ../clips/person_c

# one person only: 15 s of movement that is not a gesture
python record_clip.py --recorder person_c --preset busy --out-dir ../clips/person_c
```

One repeated gesture, or a script you write:

```bash
python record_clip.py --recorder person_c --gesture "Swiping Left" --pattern fast --out-dir ../clips/person_c
python record_clip.py --recorder person_c --gesture "No gesture" --pattern idle --out-dir ../clips/person_c
python record_clip.py --recorder person_c \
  --script "Thumb Up; wait 4; Swiping Left@fast; wait 1; Swiping Right@fast" \
  --out-dir ../clips/person_c
```

Replace `person_c` with the person's name. Each command writes `../clips/person_c/<name>.mp4` and the matching `.json`.

### Run one person's folder

One file, original demo and the poster adaptive setting. Logs go to `runs/person_c/`, scores to `results/person_c/`:

```bash
python baseline.py --source ../clips/person_c/person_c_mixed_steady_20261207-120000.mp4 \
  --stride 2 --device cpu --threads 4 --no-display \
  --out-dir ../runs/person_c

python adaptive.py --source ../clips/person_c/person_c_mixed_steady_20261207-120000.mp4 \
  --threshold 3 --active-stride 2 --idle-stride 8 --hold 1 \
  --device cpu --threads 4 --no-display \
  --out-dir ../runs/person_c

python evaluate.py ../runs/person_c --out-dir ../results/person_c
```

Every clip in that folder. Stride 2 only:

```bash
for f in ../clips/person_c/*.mp4; do
  python baseline.py --source "$f" --stride 2 --device cpu --threads 4 --no-display \
    --out-dir ../runs/person_c
done
python evaluate.py ../runs/person_c --out-dir ../results/person_c
```

Strides 1, 2, and 4 together with the poster adaptive setting. Finished runs are skipped, so stopping and pasting the same command continues the grid.

```bash
python sweep.py --clips ../clips/person_c/*.mp4 \
  --baseline-strides 1 2 4 \
  --thresholds 3 --active-strides 2 --idle-strides 8 --holds 1 \
  --reference fixed_stride2 \
  --device cpu --threads 4 --jobs 2 \
  --out-dir ../runs/person_c --results ../results/person_c

python motion_stats.py --clips ../clips/person_c/*.mp4
```

Clips that are still loose in `clips/` (the set already in the repo) are selected by name instead of by folder:

```bash
python sweep.py --recorder person_c \
  --baseline-strides 1 2 4 \
  --thresholds 3 --active-strides 2 --idle-strides 8 --holds 1 \
  --reference fixed_stride2 \
  --device cpu --threads 4 --jobs 2 \
  --out-dir ../runs/person_c --results ../results/person_c
```

### Run every person's folder

```bash
python sweep.py --clips ../clips/*/*.mp4 \
  --baseline-strides 1 2 4 \
  --thresholds 3 --active-strides 2 --idle-strides 8 --holds 1 \
  --reference fixed_stride2 \
  --device cpu --threads 4 --jobs 2 \
  --out-dir ../runs/all --results ../results/all
```

That glob is `clips/<name>/*.mp4`. It does not include files sitting directly in `clips/`. For the shared folder the repo has today, this runs everyone:

```bash
./run_baselines.sh
./run_baselines.sh cpu 4 1 2 4
```

`./run_baselines.sh` takes device, thread count, then the strides. The default is `cpu`, 4 threads, strides 1 2 3 4. It writes under `project_extension/runs/` and then calls `evaluate.py`.

### Score a run folder

```bash
python evaluate.py ../runs/person_c --out-dir ../results/person_c
python evaluate.py ../runs/person_c --recorder person_c --out-dir ../results/person_c
python evaluate.py ../runs/all --tolerance 1.0 --out-dir ../results/all
python evaluate.py
```

The last command scores every run in `project_extension/runs`.

### Reproduce the sweep, the timing, and the figures

Tuning set: Person B's and Person C's clips (72 gestures). Report set, used only after the settings were frozen: Person A's clips, including `busy` (36 gestures). The pick rule and the three frozen settings are written up in [FINAL_SETTINGS.md](FINAL_SETTINGS.md).

**The run logs and score tables are not in this repo.** `runs/`, `runs_sweep/`, `runs_timing/`, `results/`, `results_sweep/`, and `results_timing/` are gitignored. The clips and the figures are included. To reproduce the numbers, run the sweep and the timing below yourself; they create those folders. Run them in this order, because the plot commands at the end read their output. Your numbers will differ somewhat from the ones in Results, especially compute time, which depends on the laptop.

The 24-setting grid that was actually run (threshold × active stride × idle stride, hold fixed at 1 s), with the fixed strides 1, 2, and 4 that the pick rule compares against:

```bash
python sweep.py --jobs 2 \
  --recorder person_b person_c \
  --baseline-strides 1 2 4 \
  --thresholds 1 1.5 2 3 \
  --active-strides 1 2 \
  --idle-strides 4 6 8 \
  --holds 1 \
  --reference fixed_stride2 \
  --out-dir ../runs_sweep --results ../results_sweep
```

That grid is 24 adaptive settings plus the 3 fixed strides. The printed pick uses stride 2 as the reference (at most one extra miss, at most 0.2 s of extra median latency, then the fewest model runs). Fixed-stride runs that already exist in `project_extension/runs/` for the same clips (for example from `run_baselines.sh`) are also included in the score. If you already have those, you can drop `--baseline-strides 1 2 4`. The ranking is also written to `results_sweep/ranking.txt`.

Add one extra cell without rerunning the grid (`--burst`, or another threshold):

```bash
python sweep.py --recorder person_b person_c \
  --thresholds 1.5 --active-strides 2 --idle-strides 6 --holds 1 --burst \
  --reference fixed_stride2 \
  --out-dir ../runs_sweep --results ../results_sweep
```

Timing alternates methods and repeats so no setting always runs while the laptop is cold. Leave the machine idle and plugged in. This is a long run (on the order of half an hour or more).

```bash
python timing.py \
  --adaptive adaptive_t3_a2_i8_h1 adaptive_t1.5_a2_i8_h1 adaptive_t1.5_a2_i6_h1 \
  --strides 1 2 4 \
  --recorder person_a --repeats 3 --device cpu --threads 4 \
  --dry-run

python timing.py \
  --adaptive adaptive_t3_a2_i8_h1 adaptive_t1.5_a2_i8_h1 adaptive_t1.5_a2_i6_h1 \
  --strides 1 2 4 \
  --recorder person_a --repeats 3 --device cpu --threads 4
```

Each laptop writes `results_timing/timing_summary.csv`, the report-set accuracy tables in `results_timing/accuracy/`, and the run logs in `runs_timing/`. The reported compute is the mean over three laptops. With one laptop, rename its file to `timing_summary_<laptop>.csv` and the steps below still work. With several, rename each file the same way, collect them in one `results_timing/` folder, then:

```bash
python combine_timing.py
python plot.py timing-combined ../results_timing --out timing_combined.png
```

`combine_timing.py` never mixes raw seconds across laptops. It divides each machine by its own stride-2 time, then averages those ratios.

Redraw the figures in `figures/`. These read `results_sweep/`, `results_timing/`, and `runs_timing/`, so run the sweep and the timing first. The timeline plot takes one run folder from `runs_timing/`; the name below is the one used for the figure.

```bash
python plot.py pick ../results_sweep --reference fixed_stride2 --out pick_results_sweep.png
python plot.py tradeoff ../results_sweep \
  --title "Tuning set: accuracy vs. compute" \
  --highlight adaptive_t3_a2_i8_h1 adaptive_t1.5_a2_i8_h1 adaptive_t1.5_a2_i6_h1 \
  --out tradeoff_results_sweep.png
python plot.py tradeoff ../results_timing/accuracy \
  --title "Report set (held out): accuracy vs. compute" \
  --highlight adaptive_t3_a2_i8_h1 adaptive_t1.5_a2_i8_h1 adaptive_t1.5_a2_i6_h1 \
  --out tradeoff_report.png
python plot.py patterns ../results_timing/accuracy \
  --methods fixed_stride1 fixed_stride2 fixed_stride4 \
            adaptive_t3_a2_i8_h1 adaptive_t1.5_a2_i8_h1 adaptive_t1.5_a2_i6_h1 \
  --out patterns_report.png
python plot.py timeline \
  ../runs_timing/person_a_mixed_steady_20261129-114613__adaptive_t1.5_a2_i8_h1__rep1 \
  --out timeline_report.png
python plot.py timing ../results_timing --out timing.png
```

## Results

Numbers below are the held-out report set (Person A, 36 labelled gestures) unless noted. Compute is the mean, over three MacBooks, of (model time + motion-check time) divided by that laptop's stride-2 compute. The selected setting is `adaptive_t3_a2_i8_h1`.

| Method | Frames the model ran on | Gestures detected | Median latency | False gestures / min | Compute vs stride 2 |
|---|---:|---:|---:|---:|---:|
| Stride 1 | 100% | 35/36 (97%) | 0.83 s | 0.41 | 2.00× |
| Stride 2 (original demo) | 50% | 36/36 | 0.83 s | 0.00 | 1.00× |
| Stride 4 | 25% | 36/36 | 0.95 s | 0.00 | 0.49× |
| Adaptive, threshold 3, active 2, idle 8 | 23% | 36/36 | 0.83 s | 0.81 | 0.53× |
| Adaptive, threshold 1.5, active 2, idle 8 | 26% | 36/36 | 0.83 s | 0.00 | 0.60× |
| Adaptive, threshold 1.5, active 2, idle 6 | 29% | 36/36 | 0.83 s | 0.00 | 0.65× |

Relative to the original demo, the selected setting runs the model on 23% of frames (50% for stride 2) and uses 0.53× the compute, motion check included. Median latency matches stride 2 at 0.83 s. Stride 4 is slightly cheaper (0.49×) and 0.12 s slower to the first correct prediction. The selected threshold adds about 0.8 false gestures per minute on this set; the two threshold-1.5 settings do not, and they cost 0.60× and 0.65×.

By clip type the selected setting stays in a narrow band: 21% of frames on fast gestures, 23% on the 4 s pauses, 25% on the 1 s pauses, and 24% on the no-gesture `busy` clip. Stride 2 is 50% on every clip.

On the tuning set the same rule (at most one missed gesture versus stride 2, and at most 0.2 s of extra median latency, then the fewest model runs) kept 10 of 24 adaptive settings. The pick ran on 23% of frames, detected 66 of 72 gestures, and had a 0.50 s median latency. Latency on the report set is higher for every method, including stride 2; the comparison that matters is within a set.

![How the adaptive setting was picked on the tuning set](figures/pick_results_sweep.png)

*Tuning set. Grey points fail the detection or latency rule. The circled point is the passing setting with the fewest model runs: threshold 3, active stride 2, idle stride 8.*

![Tuning set accuracy against the share of frames the model ran on](figures/tradeoff_results_sweep.png)

*Tuning set. The red line is fixed stride. The three marked adaptive settings are the ones frozen for the report set.*

![Report set accuracy against the share of frames the model ran on](figures/tradeoff_report.png)

*Held-out report set. Detection stays at 100% for stride 2, stride 4, and all three adaptive settings. Stride 4 is the latency outlier. The selected setting (light green) is the false-positive outlier.*

![Share of frames the model ran on, by clip type](figures/patterns_report.png)

*The adaptive bars move a few points with the clip. The fixed-stride bars do not.*

![Motion, model calls, and the on-screen prediction for one clip](figures/timeline_report.png)

*One mixed clip, threshold 1.5, active stride 2, idle stride 8. Motion peaks line up with the marked gestures, and those peaks are where the model runs densely. Idle gaps run every 8th frame. Green is the correct class on screen; red is a wrong class.*

![Compute relative to stride 2, mean of three laptops](figures/timing_combined.png)

*Bars are the mean ratio to stride 2 on the same laptop. The grey cap is the motion check (about 11–13% of adaptive compute). Dots are the three laptops.*

The motion check itself is a 64×64 grayscale difference, about 0.9 ms per frame.

What this dataset does not show: the clips are scripted webcam takes, so a new room, camera, or unscripted session can need a new `--threshold`. Check that with `motion_stats.py` before trusting a setting on new footage.

## Layout

| Path | Role |
|---|---|
| `run_all.sh` | Runs the sweep, the timing, the figures, and the demo video in one go. |
| `code/tsm_common.py` | Model load, preprocessing, smoothing. Shared by every method. |
| `code/runner.py` | Frame loop, logging, timing. |
| `code/baseline.py` | Fixed stride. |
| `code/adaptive.py` | Motion-aware sampling. |
| `code/demo_split.py` | Side-by-side live demo, original vs adaptive. |
| `code/record_clip.py` | Webcam capture with labels. See [RECORDING.md](RECORDING.md). |
| `code/motion_stats.py` | Motion scores, for choosing a threshold. |
| `code/sweep.py` | Grid of settings over a set of clips, then rank them. |
| `code/evaluate.py` | Score runs against the label files. |
| `code/timing.py` | Alternated, repeated timing of frozen settings. |
| `code/combine_timing.py` | Average per-laptop ratios to stride 2. |
| `code/plot.py` | Figures in `figures/`. |
| `code/run_baselines.sh` | Every clip at several strides, then evaluate. |
| `clips/` | Shared `.mp4` + `.json` pairs already in the repo. New recordings go in `clips/<name>/`. |
| `runs/`, `runs/<name>/`, `runs_sweep/`, `runs_timing/` | Per-run `frames.csv` and `summary.json`. Created when you run the scripts; not in the repo. |
| `results/`, `results/<name>/`, `results_sweep/`, `results_timing/` | Score tables. Report-set accuracy is `results_timing/accuracy/`. Created when you run the scripts; not in the repo. |
| `figures/` | The plots above. |
| `weights/` | Jester checkpoint, downloaded on the first run; not in the repo. |
| [FINAL_SETTINGS.md](FINAL_SETTINGS.md) | Frozen settings and the pick rule. |
