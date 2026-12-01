"""Run many adaptive settings (and optionally fixed strides) over a set of clips,
then score them and rank the settings.

Every combination of --thresholds x --active-strides x --idle-strides x --holds
x --reset-after is run on every selected clip. Finished runs are skipped, so
you can stop with Ctrl+C and rerun the same command to continue, or widen
the grid later without redoing anything.

Scoring includes the existing fixed-stride baseline runs for the same clips
(from project_extension/runs) so the ranking can compare against stride 1.
Pre-agreed pick: fewest model calls among settings that detect at most
--max-missed more gestures than stride 1 and whose median latency is at most
--max-extra-latency seconds worse.

Examples:
    # step 2: core grid on the tuning set (defaults: Jenna + Jing's clips,
    # thresholds 1 1.5 2 3 x idle strides 4 6 8 x holds 0.5 1 = 24 settings)
    python sweep.py --jobs 2

    # step 4: try the extras on the best setting
    python sweep.py --thresholds 1.5 --idle-strides 6 --holds 1 --burst
    python sweep.py --thresholds 1.5 --idle-strides 0 --holds 1 --reset-after 3

    # fixed-stride baselines for clips that don't have them yet (no adaptive runs)
    python sweep.py --recorder jing --baseline-strides 1 2 3 4 --no-adaptive --out-dir ../runs

    # step 5: frozen settings on the report set
    python sweep.py --recorder ivy --thresholds 1.5 --idle-strides 6 --holds 1 \\
        --out-dir ../runs_report --results ../results_report

Accuracy is identical however the runs are scheduled, so --jobs 2 (two runs in
parallel) is fine here. Don't use --jobs for timing measurements.
"""
import argparse
import contextlib
import csv
import io
import glob
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CLIPS_DIR = os.path.abspath(os.path.join(HERE, "..", "clips"))
RUNS_DIR = os.path.abspath(os.path.join(HERE, "..", "runs"))


def select_clips(paths=None, recorders=None, patterns=None):
    """[(abs mp4 path, labels dict)] for explicit paths, or every clip by these recorders."""
    mp4s = paths or sorted(glob.glob(os.path.join(CLIPS_DIR, "*.mp4")))
    out = []
    for mp4 in mp4s:
        js = os.path.splitext(mp4)[0] + ".json"
        if not os.path.exists(js):
            continue
        with open(js) as f:
            labels = json.load(f)
        if not paths and recorders and labels.get("recorder") not in recorders:
            continue
        if patterns and labels.get("pattern") not in patterns:
            continue
        out.append((os.path.abspath(mp4), labels))
    if not out:
        raise SystemExit("No clips matched (check --recorder / --clips).")
    return out


def method_tag(threshold, active_stride, idle_stride, hold, burst=False, reset_after=0.0):
    """Method name for an adaptive setting (also used by adaptive.py)."""
    tag = f"adaptive_t{threshold:g}_a{active_stride}_i{idle_stride}_h{hold:g}"
    if burst:
        tag += "_burst"
    if reset_after:
        tag += f"_r{reset_after:g}"
    return tag


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recorder", nargs="+", default=["jenna", "jing"],
                   help="whose clips to use (default: jenna jing = tuning set; ivy = report set)")
    p.add_argument("--clips", nargs="+", help="explicit .mp4 paths instead of --recorder")
    p.add_argument("--pattern", nargs="+", help="only these clip patterns, e.g. fast_gestures")
    p.add_argument("--thresholds", nargs="+", type=float, default=[1, 1.5, 2, 3])
    p.add_argument("--active-strides", nargs="+", type=int, default=[1])
    p.add_argument("--idle-strides", nargs="+", type=int, default=[4, 6, 8])
    p.add_argument("--holds", nargs="+", type=float, default=[0.5, 1.0])
    p.add_argument("--reset-after", nargs="+", type=float, default=[0.0])
    p.add_argument("--burst", action="store_true", help="add --burst to every adaptive setting")
    p.add_argument("--no-adaptive", action="store_true", help="only run --baseline-strides")
    p.add_argument("--baseline-strides", nargs="*", type=int, default=[],
                   help="also run these fixed strides in this sweep (normally they already exist in ../runs)")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--jobs", type=int, default=1, help="runs in parallel (accuracy only, not for timing)")
    p.add_argument("--out-dir", default=os.path.join(HERE, "..", "runs_sweep"))
    p.add_argument("--results", default=os.path.join(HERE, "..", "results_sweep"))
    p.add_argument("--reference", default="fixed_stride1", help="method the pick rule compares against")
    p.add_argument("--max-missed", type=int, default=1, help="pick rule: gestures missed vs the reference")
    p.add_argument("--max-extra-latency", type=float, default=0.2, help="pick rule: extra median latency (s)")
    p.add_argument("--dry-run", action="store_true", help="list the runs without running them")
    return p.parse_args()


def build_jobs(args, clips):
    jobs = []  # (run_name, cmd)
    for mp4, _ in clips:
        stem = os.path.splitext(os.path.basename(mp4))[0]
        common = ["--source", mp4, "--no-display", "--device", args.device, "--threads", str(args.threads),
                  "--out-dir", args.out_dir]

        def cmd_for(script):
            return [sys.executable, os.path.join(HERE, script)] + common

        for s in args.baseline_strides:
            name = f"{stem}__fixed_stride{s}"
            cmd = cmd_for("baseline.py") + ["--stride", str(s), "--run-name", name]
            jobs.append((name, cmd))
        if args.no_adaptive:
            continue
        for thr, a, i, h, r in itertools.product(args.thresholds, args.active_strides, args.idle_strides,
                                                 args.holds, args.reset_after):
            name = f"{stem}__{method_tag(thr, a, i, h, args.burst, r)}"
            cmd = cmd_for("adaptive.py") + [
                "--threshold", f"{thr:g}", "--active-stride", str(a), "--idle-stride", str(i),
                "--hold", f"{h:g}", "--reset-after", f"{r:g}", "--run-name", name]
            if args.burst:
                cmd.append("--burst")
            jobs.append((name, cmd))
    return jobs


def run_job(job, out_dir):
    name, cmd = job
    if os.path.exists(os.path.join(out_dir, name, "summary.json")):
        return name, "skip"
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return name, "FAILED\n" + res.stderr[-2000:]
    return name, "ok"


def baseline_runs_for(clips, device):
    """Latest existing fixed-stride run per (clip, stride) in ../runs. Matched by
    clip file name, so runs copied from a teammate's computer count too."""
    want = {os.path.basename(mp4) for mp4, _ in clips}
    latest = {}
    for s in glob.glob(os.path.join(RUNS_DIR, "*", "summary.json")):
        with open(s) as f:
            st = json.load(f)["settings"]
        clip = os.path.basename(st["source"])
        if clip not in want or st.get("device") != device:
            continue
        if st.get("method", "").startswith("adaptive"):
            continue
        key = (clip, st["stride"])
        d = os.path.dirname(s)
        if key not in latest or os.path.getmtime(s) > os.path.getmtime(os.path.join(latest[key], "summary.json")):
            latest[key] = d
    return sorted(latest.values())


def f(v, nd=3):
    return "-" if v in ("", None) else f"{float(v):.{nd}f}"


def detected(r):
    return round(float(r["detection_rate"]) * int(r["segments"]))


def num(r, k, default=float("inf")):
    return float(r[k]) if r[k] != "" else default


def judge(overall, reference, max_missed, max_extra_latency):
    """Apply the pick rule to the pooled ('ALL') rows of summary.csv.

    Returns (ref_row, verdicts, pick_row). verdicts[method] has detect_ok,
    latency_ok (None without a reference), beaten_by (fixed strides that use no
    more model calls and are at least as good on detection, median latency and
    false positives; "" for fixed strides) and passes (all three). The pick is
    the passing adaptive setting with the fewest model calls."""
    ref = next((r for r in overall if r["method"] == reference), None)
    fixed = [r for r in overall if r["method"].startswith("fixed_stride")]
    verdicts = {}
    for r in overall:
        v = {"detect_ok": None, "latency_ok": None, "beaten_by": ""}
        if ref is not None and r["latency_s_p50"] != "" and ref["latency_s_p50"] != "":
            v["detect_ok"] = detected(r) >= detected(ref) - max_missed
            v["latency_ok"] = num(r, "latency_s_p50") <= num(ref, "latency_s_p50") + max_extra_latency
        if r["method"].startswith("adaptive"):
            v["beaten_by"] = ",".join(
                "s" + b["method"].removeprefix("fixed_stride") for b in fixed
                if num(b, "inference_fraction") <= num(r, "inference_fraction")
                and detected(b) >= detected(r)
                and num(b, "latency_s_p50") <= num(r, "latency_s_p50")
                and num(b, "false_pos_per_min", 0) <= num(r, "false_pos_per_min", 0)) or "-"
        v["passes"] = bool(v["detect_ok"] and v["latency_ok"] and v["beaten_by"] in ("", "-"))
        verdicts[r["method"]] = v
    winners = sorted((r for r in overall if r["method"].startswith("adaptive") and verdicts[r["method"]]["passes"]),
                     key=lambda r: num(r, "inference_fraction"))
    return ref, verdicts, (winners[0] if winners else None)


def load_overall(results):
    with open(os.path.join(results, "summary.csv")) as fh:
        rows = list(csv.DictReader(fh))
    return [r for r in rows if r["pattern"] == "ALL"], rows


def rank(args):
    overall, rows = load_overall(args.results)
    by_pattern = {(r["method"], r["pattern"]): r for r in rows if r["pattern"] != "ALL"}
    ref, verdicts, pick = judge(overall, args.reference, args.max_missed, args.max_extra_latency)

    overall.sort(key=lambda r: float(r["inference_fraction"]))
    patterns = sorted({p for _, p in by_pattern})
    hdr = (["method", "inf_frac", "detected", "lat_p50", "mis/seg", "fp/min", "bg_acc"] + patterns
           + ["beaten_by", "pick?"])
    table = [hdr]
    for r in overall:
        v = verdicts[r["method"]]
        ok = None if v["detect_ok"] is None else (v["detect_ok"] and v["latency_ok"])
        table.append([r["method"], f(r["inference_fraction"]), f"{detected(r)}/{r['segments']}",
                      f(r["latency_s_p50"], 2), f(r["misclass_per_seg"], 2), f(r["false_pos_per_min"], 2),
                      f(r["bg_frame_acc"], 2)] +
                     [f"{detected(by_pattern[(r['method'], p)])}/{by_pattern[(r['method'], p)]['segments']}"
                      if (r["method"], p) in by_pattern else "-" for p in patterns] +
                     [v["beaten_by"], "" if ok is None else ("yes" if ok else "no")])
    widths = [max(len(row[i]) for row in table) for i in range(len(hdr))]
    print("\nAll settings, fewest model calls first. Per-pattern columns = gestures detected;")
    print("beaten_by = fixed strides at least as good on detection, latency and false positives with no more calls.")
    for j, row in enumerate(table):
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))
        if j == 0:
            print("  ".join("-" * w for w in widths))
    if ref is None:
        print(f"\n(no {args.reference} run for these clips, so no pick rule applied)")
        return
    print(f"\nReference {args.reference}: {detected(ref)}/{ref['segments']} detected, median latency "
          f"{f(ref['latency_s_p50'], 2)} s. Rule: miss at most {args.max_missed} more, "
          f"latency at most +{args.max_extra_latency} s.")
    if pick:
        print(f"PICK: {pick['method']}  ({float(pick['inference_fraction']):.0%} of frames, "
              f"{detected(pick)}/{pick['segments']} detected, median latency {f(pick['latency_s_p50'], 2)} s)")
    else:
        print("No adaptive setting meets the rule without being beaten by a fixed stride; "
              "widen the grid or relax the rule.")


def main():
    args = parse_args()
    args.out_dir = os.path.abspath(args.out_dir)
    args.results = os.path.abspath(args.results)
    clips = select_clips(args.clips, args.recorder, args.pattern)
    jobs = build_jobs(args, clips)
    todo = [j for j in jobs if not os.path.exists(os.path.join(args.out_dir, j[0], "summary.json"))]
    print(f"{len(clips)} clips, {len(jobs)} runs ({len(jobs) - len(todo)} already done) -> {args.out_dir}")
    if args.dry_run:
        for name, _ in todo:
            print("  ", name)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for k, (name, status) in enumerate(pool.map(lambda j: run_job(j, args.out_dir), todo), 1):
                el = time.time() - t0
                eta = el / k * (len(todo) - k)
                print(f"[{k}/{len(todo)}] {status:4s} {name}   ({el / 60:.1f} min, ~{eta / 60:.0f} min left)", flush=True)
    except KeyboardInterrupt:
        print("\nStopped. Rerun the same command to continue where it left off.")
        return

    run_dirs = [os.path.join(args.out_dir, n) for n, _ in jobs
                if os.path.exists(os.path.join(args.out_dir, n, "summary.json"))]
    if os.path.abspath(args.out_dir) != RUNS_DIR:
        run_dirs += baseline_runs_for(clips, args.device)
    res = subprocess.run([sys.executable, os.path.join(HERE, "evaluate.py"), "--out-dir", args.results, *run_dirs],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout, res.stderr)
        return
    print(f"\nScored {len(run_dirs)} runs -> {args.results} (per_run.csv, summary.csv, by_segment.csv)")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rank(args)
    print(buf.getvalue(), end="")
    with open(os.path.join(args.results, "ranking.txt"), "w") as fh:
        fh.write(buf.getvalue())
    print(f"\n(ranking saved to {os.path.join(args.results, 'ranking.txt')})")


if __name__ == "__main__":
    main()
