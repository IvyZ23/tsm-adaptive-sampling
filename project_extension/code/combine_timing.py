"""Combine timing results from several laptops.

Each person runs timing.py on their own laptop, then renames
results_timing/timing_summary.csv to timing_summary_<name>.csv and puts it in
one person's results_timing/ folder. This script compares methods *within*
each laptop (compute relative to --reference on that laptop) and then averages
those ratios across laptops. Raw seconds are never mixed between laptops,
because the laptops run at different speeds.

    python combine_timing.py                      # results_timing/timing_summary_*.csv
    python combine_timing.py a.csv b.csv c.csv    # explicit files

Prints a table and writes results_timing/timing_combined.csv with, per method:
    inference_fraction        share of frames the model ran on (same on every laptop)
    vs_ref_<name>             compute / reference compute on that laptop
    vs_ref_mean, _min, _max   across laptops
    saving_vs_ref_mean        1 - vs_ref_mean (e.g. 0.45 = 45% less compute)
    motion_share_mean         share of the method's compute spent on the motion check
    ms_per_frame_<name>       compute per video frame on that laptop (context only)
"""
import argparse
import csv
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TIMING_DIR = os.path.abspath(os.path.join(HERE, "..", "results_timing"))


def read(path):
    with open(path) as f:
        return {r["method"]: r for r in csv.DictReader(f)}


def laptop_name(path):
    base = os.path.splitext(os.path.basename(path))[0]
    return base.removeprefix("timing_summary_").removeprefix("timing_summary") or base


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", help="timing_summary CSVs (default: results_timing/timing_summary_*.csv)")
    p.add_argument("--reference", default="fixed_stride2", help="method the ratios are relative to")
    p.add_argument("--out", default=os.path.join(TIMING_DIR, "timing_combined.csv"))
    args = p.parse_args()

    files = args.files or sorted(glob.glob(os.path.join(TIMING_DIR, "timing_summary_*.csv")))
    if not files:
        raise SystemExit(f"No timing_summary_*.csv files in {TIMING_DIR}")
    laptops = {laptop_name(f): read(f) for f in files}

    methods = list(next(iter(laptops.values())))
    for name, rows in laptops.items():
        if args.reference not in rows:
            raise SystemExit(f"{name}: no {args.reference} row, so it can't be compared")
        missing = set(methods) - set(rows)
        if missing:
            print(f"note: {name} is missing {sorted(missing)}; those rows use the other laptops only")

    out = []
    for m in methods:
        row = {"method": m}
        fracs = {float(rows[m]["inference_fraction"]) for rows in laptops.values() if m in rows}
        if len(fracs) > 1:
            print(f"WARNING: {m} ran the model on different shares of frames on different laptops {fracs}; "
                  "were the clips or settings different?")
        row["inference_fraction"] = fracs.pop()
        ratios, shares = [], []
        for name, rows in laptops.items():
            if m not in rows:
                row[f"vs_ref_{name}"] = None
                continue
            r, ref = rows[m], rows[args.reference]
            ratio = float(r["compute_s_median"]) / float(ref["compute_s_median"])
            row[f"vs_ref_{name}"] = ratio
            ratios.append(ratio)
            shares.append(float(r["motion_check_s_median"]) / float(r["compute_s_median"]))
        row["vs_ref_mean"] = float(np.mean(ratios))
        row["vs_ref_min"] = float(np.min(ratios))
        row["vs_ref_max"] = float(np.max(ratios))
        row["saving_vs_ref_mean"] = 1.0 - row["vs_ref_mean"]
        row["motion_share_mean"] = float(np.mean(shares))
        for name, rows in laptops.items():
            row[f"ms_per_frame_{name}"] = float(rows[m]["compute_ms_per_frame"]) if m in rows else None
        out.append(row)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    names = list(laptops)
    print(f"Compute relative to {args.reference} on the same laptop ({len(names)} laptops: {', '.join(names)})\n")
    hdr = ["method", "frames_run"] + names + ["mean", "range", "saving", "motion_check"]
    table = [hdr]
    for r in out:
        table.append([r["method"], f"{r['inference_fraction']:.0%}"] +
                     [f"{r[f'vs_ref_{n}']:.2f}" if r[f"vs_ref_{n}"] is not None else "-" for n in names] +
                     [f"{r['vs_ref_mean']:.2f}", f"{r['vs_ref_min']:.2f}-{r['vs_ref_max']:.2f}",
                      f"{r['saving_vs_ref_mean']:+.0%}".replace("+", ""), f"{r['motion_share_mean']:.0%}"])
    widths = [max(len(t[i]) for t in table) for i in range(len(hdr))]
    for j, t in enumerate(table):
        print("  ".join(c.ljust(wd) for c, wd in zip(t, widths)))
        if j == 0:
            print("  ".join("-" * wd for wd in widths))
    print("\nsaving = less compute than the reference (negative = more). "
          "motion_check = share of that method's compute spent on the motion check.")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
