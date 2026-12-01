"""Score runs against the clip labels from record_clip.py.

For every run folder (made by baseline.py, or later by the adaptive script) it
looks up the source clip's <clip>.json and computes:

  Accuracy / responsiveness (from the *smoothed* prediction the demo shows)
    detection_rate      gesture segments where the correct class appears
                        between segment start and segment end + --tolerance
    latency_s           time from segment start to the first correct
                        prediction (detected segments only)
    seg_frame_acc       fraction of frames inside segments showing the right class
    misclass_per_seg    wrong gesture predictions that start inside a segment
                        window, per segment
    false_pos_per_min   gesture predictions that start outside any segment
                        window, per minute of background
    bg_frame_acc        fraction of background frames showing "No gesture"
  Efficiency (copied from summary.json)
    inference_calls, inference_fraction, inference_ms_mean, model_time_s,
    avg_cpu_percent

Writes to results/:
    per_run.csv      one row per run
    summary.csv      runs grouped by method and the clip's pattern tag
    segments.csv     one row per gesture per run
    by_segment.csv   gestures grouped by speed, pause before the gesture, and
                     gesture class, so mixed clips are broken down too

Examples:
    python evaluate.py                       # every run in project_extension/runs
    python evaluate.py ../runs/*stride2*     # selected runs
    python evaluate.py --recorder jenna      # only Jenna's clips
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

from tsm_common import CATEGORIES, HERE

NO_GESTURE = CATEGORIES.index("No gesture")
RUNS_DIR = os.path.abspath(os.path.join(HERE, "..", "runs"))
RESULTS_DIR = os.path.abspath(os.path.join(HERE, "..", "results"))
CLIPS_DIR = os.path.abspath(os.path.join(HERE, "..", "clips"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run folders (default: all in project_extension/runs)")
    p.add_argument("--tolerance", type=float, default=1.0,
                   help="seconds after a segment ends that a correct prediction still counts (smoothing lags)")
    p.add_argument("--recorder", nargs="+", help="only score clips by these recorders, e.g. --recorder ivy jing")
    p.add_argument("--out-dir", default=RESULTS_DIR)
    return p.parse_args()


def load_frames(run_dir):
    with open(os.path.join(run_dir, "frames.csv")) as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t_video_s"]) for r in rows])
    pred = np.array([int(r["smoothed_pred"]) for r in rows])
    return t, pred


def find_labels(source):
    """Label file next to the clip; if the run came from another computer (its
    path doesn't exist here), look for the same clip name in our clips/."""
    path = os.path.splitext(source)[0] + ".json"
    if not os.path.exists(path):
        path = os.path.join(CLIPS_DIR, os.path.splitext(os.path.basename(source))[0] + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def method_name(settings):
    if settings.get("method"):
        return settings["method"]
    return f"fixed_stride{settings['stride']}"


def score_run(run_dir, tolerance):
    with open(os.path.join(run_dir, "summary.json")) as f:
        summary = json.load(f)
    settings = summary["settings"]
    labels = find_labels(settings["source"])
    if labels is None:
        print(f"skip {os.path.basename(run_dir)}: no label file next to {settings['source']}")
        return None, []
    t, pred = load_frames(run_dir)

    segs = [s for s in labels["segments"] if s["label"] != "No gesture"]
    in_window = np.zeros(len(t), dtype=bool)
    expected = np.full(len(t), NO_GESTURE)  # class each frame is allowed to show
    seg_rows = []
    for s in segs:
        cls = CATEGORIES.index(s["label"])
        inside = (t >= s["start_s"]) & (t <= s["end_s"])
        window = (t >= s["start_s"]) & (t <= s["end_s"] + tolerance)
        in_window |= window
        expected[window] = cls
        hits = np.where(window & (pred == cls))[0]
        seg_rows.append({
            "run": os.path.basename(run_dir),
            "method": method_name(settings),
            "device": settings["device"],
            "clip": labels["video"],
            "label": s["label"],
            "recorder": labels.get("recorder", ""),
            "speed": s.get("speed") or labels.get("pattern", ""),
            "pause_before_s": s.get("pause_before_s"),
            "pause_bucket": pause_bucket(s.get("pause_before_s")),
            "start_s": s["start_s"],
            "detected": len(hits) > 0,
            "latency_s": float(t[hits[0]] - s["start_s"]) if len(hits) else None,
            "frame_acc": float(np.mean(pred[inside] == cls)) if inside.any() else None,
            "n_frames": int(inside.sum()),
        })

    bg = ~in_window
    # A false positive is the smoothed prediction switching to a gesture class
    # on a background frame.
    onsets = np.zeros(len(pred), dtype=bool)
    onsets[1:] = (pred[1:] != pred[:-1]) & (pred[1:] != NO_GESTURE)
    onsets[0] = pred[0] != NO_GESTURE
    n_fp = int((onsets & bg).sum())
    # A misclassification is switching to the wrong gesture class inside a segment window.
    n_mis = int((onsets & in_window & (pred != expected)).sum())
    fps = settings.get("source_fps") or labels["fps"]
    bg_minutes = bg.sum() / fps / 60.0

    detected = [r for r in seg_rows if r["detected"]]
    seg_frames = sum(r["n_frames"] for r in seg_rows)
    row = {
        "run": os.path.basename(run_dir),
        "method": method_name(settings),
        "device": settings["device"],
        "clip": labels["video"],
        "gesture": labels["gesture"],
        "pattern": labels.get("pattern", ""),
        "recorder": labels.get("recorder", ""),
        "segments": len(seg_rows),
        "detected": len(detected),
        "detection_rate": len(detected) / len(seg_rows) if seg_rows else None,
        "latency_s_mean": float(np.mean([r["latency_s"] for r in detected])) if detected else None,
        "seg_frame_acc": (sum(r["frame_acc"] * r["n_frames"] for r in seg_rows if r["frame_acc"] is not None)
                          / seg_frames) if seg_frames else None,
        "misclassifications": n_mis,
        "false_positives": n_fp,
        "bg_minutes": bg_minutes,
        "false_pos_per_min": n_fp / bg_minutes if bg_minutes > 0 else None,
        "bg_frame_acc": float(np.mean(pred[bg] == NO_GESTURE)) if bg.any() else None,
        "frames": summary["frames"],
        "inference_calls": summary["inference_calls"],
        "inference_fraction": summary["inference_fraction"],
        "inference_ms_mean": summary["inference_ms"]["mean"],
        "model_time_s": summary["total_model_time_s"],
        # model + motion check (adaptive); same as model_time_s for fixed strides
        "compute_time_s": summary.get("total_compute_time_s", summary["total_model_time_s"]),
        "avg_cpu_percent": summary["avg_cpu_percent"],
    }
    return row, seg_rows


def pause_bucket(p):
    if p is None:
        return ""
    # Measured pauses: short_waits ~2 s, mixed_steady/fast_gestures ~5 s,
    # mixed_wakeup ~11 s.
    if p < 3.5:
        return "short(<3.5s)"
    if p <= 8:
        return "normal(3.5-8s)"
    return "long(>8s)"


def aggregate_segments(segs):
    det = [s for s in segs if s["detected"]]
    lats = [s["latency_s"] for s in det]
    accs = [s["frame_acc"] for s in segs if s["frame_acc"] is not None]
    return {
        "segments": len(segs),
        "detection_rate": len(det) / len(segs) if segs else None,
        "latency_s_mean": float(np.mean(lats)) if lats else None,
        "latency_s_p50": float(np.median(lats)) if lats else None,
        "seg_frame_acc": float(np.mean(accs)) if accs else None,
    }


def print_table(rows, cols):
    table = [[h for _, h in cols]] + [[fmt(r[k], 1 if k == "avg_cpu_percent" else 3) for k, _ in cols] for r in rows]
    widths = [max(len(r[i]) for r in table) for i in range(len(cols))]
    for j, r in enumerate(table):
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
        if j == 0:
            print("  ".join("-" * w for w in widths))


def aggregate(rows, latencies):
    """Pool runs: totals for counts, call-weighted mean for inference time."""
    segs = sum(r["segments"] for r in rows)
    det = sum(r["detected"] for r in rows)
    bg_min = sum(r["bg_minutes"] for r in rows)
    fp = sum(r["false_positives"] for r in rows)
    mis = sum(r["misclassifications"] for r in rows)
    calls = sum(r["inference_calls"] for r in rows)
    frames = sum(r["frames"] for r in rows)
    seg_acc = [r["seg_frame_acc"] for r in rows if r["seg_frame_acc"] is not None]
    bg_acc = [r["bg_frame_acc"] for r in rows if r["bg_frame_acc"] is not None]
    return {
        "runs": len(rows),
        "segments": segs,
        "detection_rate": det / segs if segs else None,
        "latency_s_mean": float(np.mean(latencies)) if latencies else None,
        "latency_s_p50": float(np.median(latencies)) if latencies else None,
        "seg_frame_acc": float(np.mean(seg_acc)) if seg_acc else None,
        "misclass_per_seg": mis / segs if segs else None,
        "false_pos_per_min": fp / bg_min if bg_min > 0 else None,
        "bg_frame_acc": float(np.mean(bg_acc)) if bg_acc else None,
        "frames": frames,
        "inference_calls": calls,
        "inference_fraction": calls / frames if frames else None,
        "inference_ms_mean": (sum(r["inference_ms_mean"] * r["inference_calls"] for r in rows if r["inference_calls"])
                              / calls) if calls else None,
        "model_time_s": sum(r["model_time_s"] for r in rows),
        "compute_time_s": sum(r["compute_time_s"] for r in rows),
        "avg_cpu_percent": float(np.mean([r["avg_cpu_percent"] for r in rows])),
    }


def fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    args = parse_args()
    run_dirs = args.runs or sorted(glob.glob(os.path.join(RUNS_DIR, "*")))
    run_dirs = [d for d in run_dirs if os.path.exists(os.path.join(d, "summary.json"))]
    if not run_dirs:
        raise SystemExit("No runs found. Run baseline.py on a recorded clip first.")

    per_run, all_segs, lat_by_run = [], [], {}
    for d in run_dirs:
        row, segs = score_run(d, args.tolerance)
        if row and args.recorder and row["recorder"] not in args.recorder:
            continue
        if row:
            per_run.append(row)
            all_segs.extend(segs)
            lat_by_run[row["run"]] = [s["latency_s"] for s in segs if s["detected"]]
    if not per_run:
        raise SystemExit("No runs had label files.")

    groups = defaultdict(list)
    for r in per_run:
        groups[(r["method"], r["device"], "ALL")].append(r)
        if r["pattern"]:
            groups[(r["method"], r["device"], r["pattern"])].append(r)
    summary = []
    for (method, device, pattern), rows in sorted(groups.items()):
        lats = [x for r in rows for x in lat_by_run[r["run"]]]
        summary.append({"method": method, "device": device, "pattern": pattern, **aggregate(rows, lats)})

    os.makedirs(args.out_dir, exist_ok=True)
    write_csv(os.path.join(args.out_dir, "per_run.csv"), per_run)
    write_csv(os.path.join(args.out_dir, "summary.csv"), summary)

    # Gesture-level breakdown: works across clips, so mixed clips contribute
    # each gesture to its own speed / pause-length / gesture group.
    seg_groups = defaultdict(list)
    for sg in all_segs:
        for facet in ("speed", "pause_bucket", "label", "recorder"):
            if sg[facet]:
                seg_groups[(sg["method"], sg["device"], facet, sg[facet])].append(sg)
    by_segment = [{"method": m, "device": d, "facet": f, "value": v, **aggregate_segments(segs)}
                  for (m, d, f, v), segs in sorted(seg_groups.items(), key=lambda kv: (kv[0][2], kv[0][3], kv[0][0], kv[0][1]))]
    write_csv(os.path.join(args.out_dir, "segments.csv"), all_segs)
    write_csv(os.path.join(args.out_dir, "by_segment.csv"), by_segment)

    cols = [("method", "method"), ("device", "dev"), ("pattern", "pattern"), ("runs", "runs"),
            ("detection_rate", "detect"), ("latency_s_mean", "lat_s"), ("seg_frame_acc", "seg_acc"),
            ("misclass_per_seg", "mis/seg"), ("false_pos_per_min", "fp/min"), ("inference_fraction", "inf_frac"),
            ("inference_ms_mean", "inf_ms"), ("model_time_s", "model_s"), ("compute_time_s", "compute_s"), ("avg_cpu_percent", "cpu%")]
    print("By clip pattern")
    print_table(summary, cols)
    if by_segment:
        print("\nBy gesture speed / pause before gesture / gesture / recorder")
        print_table(by_segment, [("facet", "facet"), ("value", "value"), ("method", "method"), ("device", "dev"),
                                 ("segments", "n"), ("detection_rate", "detect"), ("latency_s_mean", "lat_s"),
                                 ("latency_s_p50", "lat_p50"), ("seg_frame_acc", "seg_acc")])
    print(f"\nWrote per_run.csv, summary.csv, segments.csv, by_segment.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
