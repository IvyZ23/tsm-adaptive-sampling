"""Stage 3: timing. Runs fixed strides and the final adaptive settings on the
same clips, alternating between them, several times, and reports medians.

Order: repeat 1 runs every clip with every method, then repeat 2, and so on.
Within each clip the method order rotates each repeat, so no method always
goes first (when the laptop is coolest) or last. Runs one at a time; don't
use the laptop while it runs, keep it plugged in, and close heavy apps.

Settings are given as method names from the sweep ranking, e.g.
    python timing.py --adaptive adaptive_t1.5_a1_i6_h1 adaptive_t2_a2_i8_h1_burst

Defaults: Ivy's clips (report set), strides 1 and 2, 3 repeats, CPU, 4 threads.
Stop with Ctrl+C and rerun the same command to continue.

Writes to results_timing/:
    timing_runs.csv     one row per run
    timing_summary.csv  per method: medians over repeats of the totals across clips,
                        min-max range, and savings vs --reference
    accuracy            evaluate.py output for repeat 1 (accuracy is identical
                        in every repeat; the script checks that)
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

from sweep import HERE, select_clips

METHOD_RE = re.compile(r"^(?:adaptive_)?t([\d.]+)_a(\d+)_i(\d+)_h([\d.]+)(_burst)?(?:_r([\d.]+))?$")


def adaptive_flags(method):
    m = METHOD_RE.match(method)
    if not m:
        raise SystemExit(f"Can't read setting {method!r}; expected e.g. adaptive_t1.5_a1_i6_h1[_burst][_r3]")
    thr, a, i, h, burst, r = m.groups()
    flags = ["--threshold", thr, "--active-stride", a, "--idle-stride", i, "--hold", h]
    if burst:
        flags.append("--burst")
    if r:
        flags += ["--reset-after", r]
    return flags


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adaptive", nargs="+", required=True, help="final adaptive settings (method names)")
    p.add_argument("--strides", nargs="+", type=int, default=[1, 2], help="fixed strides to time")
    p.add_argument("--reference", default="fixed_stride2", help="savings are reported relative to this method")
    p.add_argument("--recorder", nargs="+", default=["ivy"])
    p.add_argument("--clips", nargs="+", help="explicit .mp4 paths instead of --recorder")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out-dir", default=os.path.join(HERE, "..", "runs_timing"))
    p.add_argument("--results", default=os.path.join(HERE, "..", "results_timing"))
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def run_name(stem, method, rep):
    return f"{stem}__{method}__rep{rep}"


def main():
    args = parse_args()
    args.out_dir, args.results = os.path.abspath(args.out_dir), os.path.abspath(args.results)
    clips = select_clips(args.clips, args.recorder)
    methods = [f"fixed_stride{s}" for s in args.strides] + \
              [m if m.startswith("adaptive_") else "adaptive_" + m for m in args.adaptive]
    for m in methods:
        if m.startswith("adaptive_"):
            adaptive_flags(m)  # fail early on a typo

    jobs = []
    for rep in range(1, args.repeats + 1):
        for k, (mp4, _) in enumerate(clips):
            shift = (rep - 1 + k) % len(methods)
            for m in methods[shift:] + methods[:shift]:
                stem = os.path.splitext(os.path.basename(mp4))[0]
                cmd = [sys.executable, os.path.join(HERE, "adaptive.py" if m.startswith("adaptive") else "baseline.py"),
                       "--source", mp4, "--no-display", "--device", args.device, "--threads", str(args.threads),
                       "--out-dir", args.out_dir, "--run-name", run_name(stem, m, rep)]
                cmd += adaptive_flags(m) if m.startswith("adaptive") else ["--stride", m.removeprefix("fixed_stride")]
                jobs.append((rep, m, stem, cmd))

    def done(j):
        return os.path.exists(os.path.join(args.out_dir, run_name(j[2], j[1], j[0]), "summary.json"))

    todo = [j for j in jobs if not done(j)]
    video_s = sum(l["duration_s"] for _, l in clips)
    print(f"{len(clips)} clips ({video_s / 60:.1f} min of video), {len(methods)} methods, {args.repeats} repeats: "
          f"{len(jobs)} runs, {len(todo)} to do -> {args.out_dir}")
    if args.dry_run:
        for j in todo:
            print(f"  rep{j[0]}  {j[2]}  {j[1]}")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    try:
        for k, (rep, m, stem, cmd) in enumerate(todo, 1):
            res = subprocess.run(cmd, capture_output=True, text=True)
            el = time.time() - t0
            status = "ok" if res.returncode == 0 else "FAILED\n" + res.stderr[-2000:]
            print(f"[{k}/{len(todo)}] rep{rep} {status:4s} {stem}  {m}   "
                  f"({el / 60:.1f} min, ~{el / k * (len(todo) - k) / 60:.0f} min left)", flush=True)
    except KeyboardInterrupt:
        print("\nStopped. Rerun the same command to continue where it left off.")
        return

    summarize(args, clips, methods, jobs)


def summarize(args, clips, methods, jobs):
    rows = []
    for rep, m, stem, _ in jobs:
        d = os.path.join(args.out_dir, run_name(stem, m, rep))
        with open(os.path.join(d, "summary.json")) as f:
            s = json.load(f)
        rows.append({"rep": rep, "method": m, "clip": stem, "frames": s["frames"],
                     "inference_fraction": s["inference_fraction"],
                     "compute_s": s.get("total_compute_time_s", s["total_model_time_s"]),
                     "model_s": s["total_model_time_s"], "policy_s": s.get("total_policy_time_s", 0.0),
                     "wall_s": s["wall_time_s"], "cpu_s": s["process_cpu_time_s"],
                     "inference_ms_p50": s["inference_ms"]["p50"], "peak_rss_mb": s["peak_rss_mb"]})
    os.makedirs(args.results, exist_ok=True)
    write_csv(os.path.join(args.results, "timing_runs.csv"), rows)

    video_s = sum(l["duration_s"] for _, l in clips)
    summary = []
    for m in methods:
        per_rep = {}
        for r in (r for r in rows if r["method"] == m):
            t = per_rep.setdefault(r["rep"], {"compute_s": 0, "policy_s": 0, "wall_s": 0, "cpu_s": 0, "frames": 0})
            for k in t:
                t[k] += r[k]
        tot = {k: np.array([t[k] for t in per_rep.values()]) for k in ("compute_s", "policy_s", "wall_s", "cpu_s")}
        frames = next(iter(per_rep.values()))["frames"]
        inf_ms = [r["inference_ms_p50"] for r in rows if r["method"] == m and r["inference_ms_p50"]]
        summary.append({
            "method": m,
            "repeats": len(per_rep),
            "inference_fraction": next(r["inference_fraction"] for r in rows if r["method"] == m),
            "compute_s_median": float(np.median(tot["compute_s"])),
            "compute_s_min": float(tot["compute_s"].min()),
            "compute_s_max": float(tot["compute_s"].max()),
            # share of the real-time budget spent computing (1.0 = all of it)
            "compute_per_video_s": float(np.median(tot["compute_s"])) / video_s,
            "compute_ms_per_frame": 1e3 * float(np.median(tot["compute_s"])) / frames,
            "motion_check_s_median": float(np.median(tot["policy_s"])),
            "wall_s_median": float(np.median(tot["wall_s"])),
            "cpu_s_median": float(np.median(tot["cpu_s"])),
            "inference_ms_p50": float(np.median(inf_ms)) if inf_ms else None,
        })
    ref = next((s for s in summary if s["method"] == args.reference), None)
    for s in summary:
        for k in ("compute_s", "cpu_s"):
            s[f"{k}_vs_ref"] = (s[f"{k}_median"] / ref[f"{k}_median"]) if ref else None
    write_csv(os.path.join(args.results, "timing_summary.csv"), summary)

    print(f"\nTiming, median of {args.repeats} repeats, totals over {len(clips)} clips "
          f"({video_s / 60:.1f} min of video). vs_ref = relative to {args.reference}.")
    hdr = ["method", "inf_frac", "compute_s", "range", "per_video_s", "ms/frame", "motion_s", "cpu_s",
           "compute_vs_ref", "cpu_vs_ref"]
    table = [hdr] + [[s["method"], f"{s['inference_fraction']:.3f}", f"{s['compute_s_median']:.1f}",
                      f"{s['compute_s_min']:.1f}-{s['compute_s_max']:.1f}", f"{s['compute_per_video_s']:.2f}",
                      f"{s['compute_ms_per_frame']:.2f}", f"{s['motion_check_s_median']:.2f}", f"{s['cpu_s_median']:.1f}",
                      f"{s['compute_s_vs_ref']:.2f}" if ref else "-", f"{s['cpu_s_vs_ref']:.2f}" if ref else "-"]
                     for s in summary]
    widths = [max(len(r[i]) for r in table) for i in range(len(hdr))]
    for j, r in enumerate(table):
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
        if j == 0:
            print("  ".join("-" * w for w in widths))

    check_identical(args, jobs)
    rep1 = [os.path.join(args.out_dir, run_name(stem, m, 1)) for rep, m, stem, _ in jobs if rep == 1]
    acc_dir = os.path.join(args.results, "accuracy")
    subprocess.run([sys.executable, os.path.join(HERE, "evaluate.py"), "--out-dir", acc_dir, *rep1],
                   capture_output=True, text=True)
    print(f"\nWrote timing_runs.csv, timing_summary.csv and accuracy/ (evaluate.py on repeat 1) to {args.results}")


def check_identical(args, jobs):
    """Accuracy should be identical across repeats: compare the predictions."""
    diffs = []
    for rep, m, stem, _ in jobs:
        if rep == 1:
            continue
        a = read_preds(os.path.join(args.out_dir, run_name(stem, m, 1)))
        b = read_preds(os.path.join(args.out_dir, run_name(stem, m, rep)))
        if a != b:
            diffs.append(f"{stem} {m} rep{rep}")
    if diffs:
        print(f"\nWARNING: predictions differ between repeats in {len(diffs)} runs, e.g. {diffs[:3]}")
    else:
        print("\nPredictions identical in every repeat (accuracy is reproducible).")


def read_preds(d):
    with open(os.path.join(d, "frames.csv")) as f:
        return [r["smoothed_pred"] for r in csv.DictReader(f)]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
