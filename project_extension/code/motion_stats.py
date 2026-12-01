"""Motion scores of the labelled clips, for choosing --threshold values to sweep.

No model runs, so this takes well under a minute. For each candidate
threshold it shows:
    bg_above     share of background frames (no gesture) with motion >= threshold
                 -> roughly how much of the idle time would still count as ACTIVE
    seg_trigger  share of gestures with at least one frame >= threshold
                 -> gestures below this are missed by the motion check entirely
    trigger_s    median time from the gesture's first SPACE to the first frame
                 >= threshold (how early the motion check fires)

Examples:
    python motion_stats.py                    # Jenna's clips (the tuning set)
    python motion_stats.py --recorder ivy jing
    python motion_stats.py --csv ../results/motion.csv   # per-frame scores for plotting
"""
import argparse
import csv

import cv2
import numpy as np

from adaptive import motion_image, motion_score
from sweep import select_clips

DEFAULT_THRESHOLDS = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]


def clip_motion(path):
    cap = cv2.VideoCapture(path)
    prev, out = None, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cur = motion_image(frame)
        out.append(motion_score(prev, cur))
        prev = cur
    cap.release()
    return np.array(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recorder", nargs="+", default=["jenna"])
    p.add_argument("--clips", nargs="+", help="explicit .mp4 paths instead of --recorder")
    p.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    p.add_argument("--csv", help="also write per-frame motion scores here")
    args = p.parse_args()

    clips = select_clips(args.clips, args.recorder)
    bg_all, seg_max, seg_series, rows = [], [], [], []
    for mp4, labels in clips:
        m = clip_motion(mp4)
        fps = labels["fps"]
        t = np.arange(len(m)) / fps
        in_seg = np.zeros(len(m), dtype=bool)
        for s in labels["segments"]:
            if s["label"] == "No gesture":
                continue
            sel = (t >= s["start_s"]) & (t <= s["end_s"])
            in_seg |= sel
            if sel.any():
                seg_max.append(m[sel].max())
                seg_series.append(m[sel])
        bg_all.append(m[~in_seg])
        rows += [{"clip": labels["video"], "frame": i, "t_s": f"{t[i]:.3f}", "motion": f"{m[i]:.3f}",
                  "in_gesture": int(in_seg[i])} for i in range(len(m))]
        print(f"{labels['video']:45s} bg p50 {np.median(m[~in_seg]):5.2f}  "
              f"gesture p50 {np.median(m[in_seg]) if in_seg.any() else float('nan'):5.2f}")

    bg = np.concatenate(bg_all)
    seg_max = np.array(seg_max)
    print(f"\n{len(clips)} clips, {len(seg_max)} gestures, {len(bg)} background frames")
    print(f"background motion  p50 {np.percentile(bg, 50):.2f}  p90 {np.percentile(bg, 90):.2f}  "
          f"p99 {np.percentile(bg, 99):.2f}")
    print(f"per-gesture peak   min {seg_max.min():.2f}  p10 {np.percentile(seg_max, 10):.2f}  "
          f"p50 {np.median(seg_max):.2f}\n")
    fps = clips[0][1]["fps"]
    print("threshold  bg_above  seg_trigger  trigger_s")
    for thr in args.thresholds:
        firsts = [np.argmax(s >= thr) / fps for s in seg_series if (s >= thr).any()]
        print(f"{thr:9g}  {np.mean(bg >= thr):8.1%}  {np.mean(seg_max >= thr):11.1%}  "
              f"{np.median(firsts) if firsts else float('nan'):9.2f}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nper-frame scores -> {args.csv}")


if __name__ == "__main__":
    main()
