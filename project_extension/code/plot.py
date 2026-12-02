"""Figures for the report and slides (PNG, into project_extension/figures/).

    python plot.py tradeoff ../results_sweep --highlight adaptive_t1.5_a1_i6_h1
        Detection, median latency and false gestures against the share of frames
        the model ran on. Fixed strides form a line; adaptive settings are dots.

    python plot.py patterns ../results_report --methods fixed_stride1 fixed_stride2 adaptive_t1.5_a1_i6_h1
        Share of frames the model ran on, per clip type (where adaptive saves).

    python plot.py timeline ../runs_report/<an adaptive run>  [--start 0 --end 40]
        One clip over time: motion score vs threshold, marked gestures, frames
        where the model ran, and what the demo displayed.

    python plot.py timing-combined ../results_timing
        Same, from combine_timing.py: mean over laptops relative to stride 2, split
        into model and motion-check time, one dot per laptop.

    python plot.py pick ../results_sweep [--reference fixed_stride2]
        How the setting was chosen: the pick rule drawn on detection and latency,
        every adaptive setting marked pass/fail, the pick circled.

    python plot.py timing ../results_timing
        Compute time per second of video (median of repeats, min-max bars).

Needs matplotlib (pip install matplotlib).
"""
import argparse
import csv
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tsm_common import CATEGORIES, HERE  # noqa: E402

FIG_DIR = os.path.abspath(os.path.join(HERE, "..", "figures"))
CLIPS_DIR = os.path.abspath(os.path.join(HERE, "..", "clips"))

# Light-mode chart tokens (reference dataviz palette).
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Fixed strides = red, adaptive = green. Red/green is hard for red-green colour-blind
# readers, so the two also differ in shape (fixed: circles on a line, adaptive: triangles)
# and bars for adaptive methods are hatched.
FIXED, ADAPT = "#ec4647", "#008a17"
FIXED_SHADES = ["#ec4647", "#a8292a", "#f59a9a", "#7a1c1d"]
ADAPT_SHADES = ["#008a17", "#5bbf6a", "#005c0f", "#9fd8a7"]
ADAPT_MARKER = "^"
GOOD, BAD = "#008a17", "#ec4647"
SHADE = "#efefef"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.labelsize": 9, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
    "text.color": INK, "font.size": 9, "lines.linewidth": 1.6,
})


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def num(v):
    return float(v) if v not in ("", None) else np.nan


ADAPT_RE = re.compile(r"^adaptive_t([\d.]+)_a(\d+)_i(\d+)_h([\d.]+)(_burst)?(?:_r([\d.]+))?$")


def pretty(method, short=False):
    """Readable method name. short=True gives a two-line label for crowded plots.
    e.g. adaptive_t1.5_a2_i8_h1 -> 'adaptive: threshold 1.5, active stride 2, idle stride 8'"""
    if method.startswith("fixed_stride"):
        s = method.removeprefix("fixed_stride")
        return f"stride {s}" + (" (original demo)" if s == "2" and not short else "")
    m = ADAPT_RE.match(method)
    if not m:
        return method.removeprefix("adaptive_").replace("_", " ")
    t, a, i, h, burst, r = m.groups()
    idle = "never" if i == "0" else i
    extra = ([] if float(h) == 1 else [f"hold {h} s"]) + (["burst"] if burst else []) + ([f"reset {r} s"] if r else [])
    if short:
        return f"threshold {t}\nactive {a}, idle {idle}" + (f", {', '.join(extra)}" if extra else "")
    return f"adaptive: threshold {t}, active stride {a}, idle stride {idle}" + "".join(f", {e}" for e in extra)


# What each recorded clip type contains (see record_clip.py PRESETS).
CLIP_TYPES = {
    "mixed_steady": "6 gestures, normal speed, 4 s pauses",
    "short_waits": "6 gestures, 1 s pauses",
    "fast_gestures": "6 fast gestures, 4 s pauses",
    "busy": "15 s of movement, no gestures",
}
CLIP_SHORT = {"mixed_steady": "4 s pauses", "short_waits": "1 s pauses",
              "fast_gestures": "fast gestures", "busy": "no gestures\n(busy)"}


def clip_type(stem):
    """'ivy_mixed_steady_b_20261129-115029' -> 'mixed_steady' (drops recorder, take and timestamp)."""
    for key in CLIP_TYPES:
        if f"_{key}_" in f"_{stem}_":
            return key
    return stem


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = name if os.path.isabs(name) else os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {path}")


def tradeoff(args):
    rows = [r for r in read_csv(os.path.join(args.results, "summary.csv")) if r["pattern"] == args.pattern]
    fixed = sorted([r for r in rows if r["method"].startswith("fixed")], key=lambda r: num(r["inference_fraction"]))
    adapt = [r for r in rows if r["method"].startswith("adaptive")]
    panels = [("detection_rate", "Gestures detected", lambda v: f"{v:.0%}"),
              ("latency_s_p50", "Median latency (s)", None),
              ("false_pos_per_min", "False gestures per minute", None)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
    hl = [r for m in args.highlight for r in adapt if r["method"] == m]  # keep the order given
    rest = [r for r in adapt if r["method"] not in args.highlight]
    hl_markers = ["^", "D", "s", "v"]
    for ax, (key, title, fmt) in zip(axes, panels):
        x = [num(r["inference_fraction"]) for r in fixed]
        ax.plot(x, [num(r[key]) for r in fixed], color=FIXED, marker="o", markersize=5, label="Fixed stride", zorder=3)
        # stride labels above the point; move to the right when the previous label is too close
        prev_x = -1
        for r in fixed:
            px = num(r["inference_fraction"])
            side = px - prev_x < 0.12
            prev_x = px if not side else -1
            ax.annotate(pretty(r["method"], short=True), (px, num(r[key])), textcoords="offset points",
                        xytext=(7, -3) if side else (0, 7), ha="left" if side else "center",
                        va="baseline", fontsize=7, color=INK2)
        ax.scatter([num(r["inference_fraction"]) for r in rest], [num(r[key]) for r in rest], s=20, marker=ADAPT_MARKER,
                   color=ADAPT, alpha=0.35, edgecolors="none", label="Other adaptive settings" if rest else None, zorder=2)
        # chosen settings: one shade and marker each, named in the legend (no text on the plot)
        for k, r in enumerate(hl):
            ax.scatter([num(r["inference_fraction"])], [num(r[key])], s=70, color=ADAPT_SHADES[k % 4],
                       marker=hl_markers[k % 4], edgecolors=SURFACE, linewidths=1.2, zorder=4 + k,
                       label=pretty(r["method"]))
        ax.set_title(title, loc="left")
        ax.set_xlabel("Share of frames the model ran on")
        ax.set_xlim(0, 1.05)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        if fmt:
            span = np.ptp([num(r[key]) for r in rows])
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0 if span > 0.05 else 1))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(args.title or f"Accuracy vs. compute ({args.pattern if args.pattern != 'ALL' else 'all clips'})",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, args.out or f"tradeoff_{os.path.basename(os.path.normpath(args.results))}.png")


def patterns(args):
    rows = read_csv(os.path.join(args.results, "summary.csv"))
    pats = sorted({r["pattern"] for r in rows if r["pattern"] != "ALL"})
    methods = args.methods or sorted({r["method"] for r in rows})
    if len(methods) > 6:
        raise SystemExit("Pick at most 6 --methods so the bars stay readable.")
    val = {(r["method"], r["pattern"]): num(r["inference_fraction"]) for r in rows}
    fig, ax = plt.subplots(figsize=(1.6 + (2.0 if len(methods) <= 4 else 2.8) * len(pats), 3.6))
    w = 0.8 / len(methods)
    for k, m in enumerate(methods):
        xs = np.arange(len(pats)) + (k - (len(methods) - 1) / 2) * w
        ys = [val.get((m, p), np.nan) for p in pats]
        is_adapt = m.startswith("adaptive")
        shades = ADAPT_SHADES if is_adapt else FIXED_SHADES
        n_before = sum(1 for mm in methods[:k] if mm.startswith("adaptive") == is_adapt)
        # one setting per line ("adaptive: threshold 3 / active stride 2 / idle stride 8") keeps the
        # legend about as narrow as the longest baseline label
        label = pretty(m).replace(", ", "\n") if is_adapt else pretty(m)
        ax.bar(xs, ys, width=w - 0.03, color=shades[n_before % 4], label=label, zorder=3,
               hatch="///" if is_adapt else None, edgecolor=SURFACE, linewidth=0)
        for x, y in zip(xs, ys):
            if not np.isnan(y):
                ax.text(x, y + 0.02, f"{y:.0%}", ha="center", fontsize=7 if len(methods) <= 4 else 6.5, color=INK2)
    ax.set_xticks(np.arange(len(pats)), [CLIP_SHORT.get(p, p.replace("_", " ")) for p in pats])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1.12)
    ax.grid(axis="x", visible=False)
    ax.set_title("Share of frames the model ran on, by clip type", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), labelspacing=0.8)
    fig.tight_layout()
    save(fig, args.out or f"patterns_{os.path.basename(os.path.normpath(args.results))}.png")


def timeline(args):
    with open(os.path.join(args.run, "summary.json")) as f:
        summary = json.load(f)
    st = summary["settings"]
    stem = os.path.splitext(os.path.basename(st["source"]))[0]
    lab_path = os.path.splitext(st["source"])[0] + ".json"
    if not os.path.exists(lab_path):
        lab_path = os.path.join(CLIPS_DIR, stem + ".json")
    with open(lab_path) as f:
        labels = json.load(f)
    rows = read_csv(os.path.join(args.run, "frames.csv"))
    t = np.array([float(r["t_video_s"]) for r in rows])
    ran = np.array([r["ran_inference"] == "1" for r in rows])
    pred = np.array([int(r["smoothed_pred"]) for r in rows])
    has_motion = "motion" in rows[0]
    motion = np.array([float(r["motion"]) for r in rows]) if has_motion else None
    lo, hi = args.start or 0, args.end or t[-1]
    sel = (t >= lo) & (t <= hi)
    segs = [s for s in labels["segments"] if s["label"] != "No gesture" and s["end_s"] >= lo and s["start_s"] <= hi]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 4.6), sharex=True,
                                        gridspec_kw={"height_ratios": [3, 0.5, 1]})
    for ax in (ax1, ax2, ax3):
        for s in segs:
            ax.axvspan(s["start_s"], s["end_s"], color=SHADE, zorder=0, lw=0)
    if has_motion:
        # neutral inks here: green/red in this figure mean correct/wrong prediction
        ax1.plot(t[sel], motion[sel], color=INK, lw=1.0, zorder=3, label="Motion score")
        # the first frames can spike (camera exposure settling); don't let them squash the plot
        ax1.set_ylim(0, max(np.percentile(motion[sel], 99.5) * 1.25, 1))
        thr = summary.get("adaptive", {}).get("threshold")
        if thr is not None:
            ax1.axhline(thr, color=INK2, lw=1, ls="--", zorder=2)
            ax1.annotate(f"threshold {thr:g}", (hi, thr), xytext=(-4, 4), textcoords="offset points",
                         ha="right", fontsize=7, color=INK2)
        ax1.set_ylabel("Motion")
    top = ax1.get_ylim()[1] if has_motion else 1
    for s in segs:
        ax1.text((s["start_s"] + s["end_s"]) / 2, top * 0.97, s["label"].replace("Zooming In With Full Hand", "Zoom In"),
                 ha="center", va="top", fontsize=7, color=INK2)
    kind = clip_type(stem)
    clip = args.title or ("Example clip: " + CLIP_TYPES[kind] if kind in CLIP_TYPES else stem)
    ax1.set_title(f"{clip}  ·  {pretty(st.get('method') or 'fixed_stride' + str(st.get('stride')))}  ·  "
                  f"model ran on {summary['inference_fraction']:.0%} of frames", loc="left")
    ax1.grid(axis="x", visible=False)

    ax2.vlines(t[sel & ran], 0, 1, color=INK2, lw=0.5)
    ax2.set_yticks([])
    ax2.set_ylabel("Model\nran", rotation=0, ha="right", va="center")
    ax2.grid(False)

    # What the demo displayed: one bar per run of the same gesture prediction.
    change = np.flatnonzero(np.diff(pred) != 0) + 1
    starts, ends = np.r_[0, change], np.r_[change, len(pred)]
    last_label_end = -np.inf
    for a, b in zip(starts, ends):
        c = pred[a]
        if c == 2 or t[b - 1] < lo or t[a] > hi:
            continue
        mid = (t[a] + t[b - 1]) / 2
        truth = next((s["label"] for s in segs if s["start_s"] - 0.1 <= mid <= s["end_s"] + 1.0), None)
        color = GOOD if truth == CATEGORIES[c] else BAD
        ax3.barh(0, t[b - 1] - t[a], left=t[a], height=0.6, color=color, zorder=3)
        if t[b - 1] - t[a] < 0.35 * (hi - lo) / 20:  # too short to label legibly
            continue
        name = CATEGORIES[c].replace("Zooming In With Full Hand", "Zoom In")
        half = len(name) * (hi - lo) / 340  # rough half-width of the label in seconds
        if mid - half < last_label_end:      # would overlap the previous label
            continue
        last_label_end = mid + half
        ax3.text(mid, 0.45, CATEGORIES[c].replace("Zooming In With Full Hand", "Zoom In"), ha="center",
                 va="bottom", fontsize=6.5, color=INK)
    ax3.set_ylim(-0.5, 1.1)
    ax3.set_yticks([])
    ax3.set_ylabel("Shown", rotation=0, ha="right", va="center")
    ax3.grid(False)
    ax3.set_xlim(lo, hi)
    ax3.set_xlabel("Time (s)   ·   grey = marked gesture   ·   green = correct gesture shown, red = wrong gesture")
    fig.tight_layout()
    save(fig, args.out or f"timeline_{os.path.basename(os.path.normpath(args.run))}.png")


def timing(args):
    rows = read_csv(os.path.join(args.results, "timing_summary.csv"))
    rows.sort(key=lambda r: num(r["compute_per_video_s"]))
    video = [num(r["compute_s_median"]) / num(r["compute_per_video_s"]) for r in rows][0]
    y = np.arange(len(rows))
    med = np.array([num(r["compute_per_video_s"]) for r in rows])
    lo = med - np.array([num(r["compute_s_min"]) for r in rows]) / video
    hi = np.array([num(r["compute_s_max"]) for r in rows]) / video - med
    colors = [ADAPT if r["method"].startswith("adaptive") else FIXED for r in rows]
    fig, ax = plt.subplots(figsize=(8, 0.5 + 0.5 * len(rows)))
    ax.barh(y, med, color=colors, height=0.6, zorder=3, edgecolor=SURFACE, linewidth=0,
            hatch=["///" if r["method"].startswith("adaptive") else None for r in rows])
    ax.errorbar(med, y, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=3, zorder=4)
    for k, r in enumerate(rows):
        ref = num(r.get("compute_s_vs_ref"))
        txt = f"{med[k]:.2f}" + (f"  ({ref:.2f}x ref)" if not np.isnan(ref) else "")
        ax.text(med[k] + hi[k] + 0.01, k, txt, va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, [pretty(r["method"]) for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(med + hi) * 1.35)
    ax.set_xlabel("Seconds of compute per second of video (median of repeats; bars = min-max)")
    ax.set_title("Compute cost  ·  red = fixed stride, green (hatched) = adaptive", loc="left")
    fig.tight_layout()
    save(fig, args.out or "timing.png")


def pick(args):
    """How the setting was chosen: the rule's two thresholds drawn on the charts,
    every adaptive setting marked pass/fail, and the cheapest passing one called out."""
    from sweep import detected, judge, load_overall, num as rnum
    overall, _ = load_overall(args.results)
    ref, verdicts, chosen = judge(overall, args.reference, args.max_missed, args.max_extra_latency)
    if ref is None:
        raise SystemExit(f"No {args.reference} row in {args.results}/summary.csv")
    fixed = sorted([r for r in overall if r["method"].startswith("fixed")], key=lambda r: rnum(r, "inference_fraction"))
    adapt = [r for r in overall if r["method"].startswith("adaptive")]
    ok = [r for r in adapt if verdicts[r["method"]]["passes"]]
    bad = [r for r in adapt if not verdicts[r["method"]]["passes"]]
    segs = int(ref["segments"])
    det_min = detected(ref) - args.max_missed
    lat_max = rnum(ref, "latency_s_p50") + args.max_extra_latency
    ref_name = pretty(args.reference).replace(" (original demo)", "")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    panels = [(axes[0], lambda r: detected(r), f"Gestures detected (of {segs})", det_min, "below",
               f"fails below {det_min}  ({ref_name}: {detected(ref)}, minus {args.max_missed})"),
              (axes[1], lambda r: rnum(r, "latency_s_p50"), "Median latency (s)", lat_max, "above",
               f"fails above {lat_max:.2f} s  ({ref_name}: {rnum(ref, 'latency_s_p50'):.2f} s, plus {args.max_extra_latency:g} s)")]
    for ax, val, title, line, fail_side, rule_txt in panels:
        ys = [val(r) for r in overall]
        pad = (max(ys) - min(ys)) * 0.12 or 1
        lo, hi = min(ys + [line]) - pad, max(ys + [line]) + pad
        ax.set_ylim(lo, hi)
        ax.axhspan(lo if fail_side == "below" else line, line if fail_side == "below" else hi,
                   color=SHADE, zorder=0, lw=0)
        ax.axhline(line, color=INK2, ls="--", lw=1, zorder=1)
        # rule text sits inside the shaded (failing) band, at the left edge
        ax.annotate(rule_txt, (0.01, line), xytext=(0, -5 if fail_side == "below" else 5),
                    textcoords="offset points", ha="left", va="top" if fail_side == "below" else "bottom",
                    fontsize=7.5, color=INK2, zorder=6,
                    bbox={"boxstyle": "square,pad=0.15", "facecolor": SHADE, "edgecolor": "none"})
        ax.plot([rnum(r, "inference_fraction") for r in fixed], [val(r) for r in fixed], color=FIXED, marker="o",
                markersize=5, label="Fixed stride", zorder=3)
        for r in fixed:
            ax.annotate(pretty(r["method"], short=True), (rnum(r, "inference_fraction"), val(r)),
                        textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7, color=INK2)
        ax.scatter([rnum(r, "inference_fraction") for r in bad], [val(r) for r in bad], s=26, color=AXIS,
                   marker=ADAPT_MARKER,
                   edgecolors="none", label="Adaptive: fails rule", zorder=2)
        ax.scatter([rnum(r, "inference_fraction") for r in ok], [val(r) for r in ok], s=32, color=ADAPT,
                   marker=ADAPT_MARKER,
                   edgecolors="none", label="Adaptive: passes rule", zorder=3)
        if chosen:
            cx, cy = rnum(chosen, "inference_fraction"), val(chosen)
            ax.axvline(cx, color=ADAPT, lw=0.8, ls=":", zorder=1)
            ax.scatter([cx], [cy], s=120, facecolors="none", edgecolors=INK, linewidths=1.4, zorder=5,
                       label="Pick: fewest model runs that passes")
            ax.annotate("pick: " + pretty(chosen["method"], short=True), (cx, cy), xytext=(-10, 9),
                        textcoords="offset points", ha="right", fontsize=7.5, color=INK, fontweight="bold")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Share of frames the model ran on")
        ax.set_xlim(0, 1.05)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    sub = (f"{len(ok)} of {len(adapt)} adaptive settings pass both rules"
           + (f" (and no fixed stride beats them). Pick = the passing setting with the fewest model runs: "
              f"{pretty(chosen['method'])}, {rnum(chosen, 'inference_fraction'):.0%} of frames." if chosen else "."))
    fig.suptitle("How the adaptive setting was picked (tuning set)", x=0.01, y=1.04, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.975, sub, ha="left", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    save(fig, args.out or f"pick_{os.path.basename(os.path.normpath(args.results))}.png")


def timing_combined(args):
    """Compute relative to the reference, averaged over laptops (combine_timing.py output).
    Each bar is split into model time and motion-check time; dots are the individual laptops."""
    rows = read_csv(args.results if args.results.endswith(".csv")
                    else os.path.join(args.results, "timing_combined.csv"))
    laptops = [k.removeprefix("vs_ref_") for k in rows[0] if k.startswith("vs_ref_")
               and k not in ("vs_ref_mean", "vs_ref_min", "vs_ref_max")]
    rows.sort(key=lambda r: num(r["vs_ref_mean"]))
    y = np.arange(len(rows))
    mean = np.array([num(r["vs_ref_mean"]) for r in rows])
    motion = mean * np.array([num(r["motion_share_mean"]) for r in rows])
    model = mean - motion
    is_adapt = [r["method"].startswith("adaptive") for r in rows]
    colors = [ADAPT if a else FIXED for a in is_adapt]
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.55 * len(rows)))
    ax.barh(y, model, color=colors, height=0.6, zorder=3, edgecolor=SURFACE, linewidth=0,
            hatch=["///" if a else None for a in is_adapt])
    ax.barh(y, motion, left=model, color=AXIS, height=0.6, zorder=3, edgecolor=SURFACE, linewidth=0)
    # laptop dots: blue / orange / purple (not red or green, which mean baseline / adaptive here)
    markers = ["o", "s", "D", "v", "P"]
    laptop_colors = ["#257de0", "#f47230", "#6a4ce2", "#f2a600", "#ee7fac"]
    for k, name in enumerate(laptops):
        # small vertical offset per laptop so near-identical values don't hide each other
        off = (k - (len(laptops) - 1) / 2) * 0.16
        ax.scatter([num(r[f"vs_ref_{name}"]) for r in rows], y + off, s=26, color=laptop_colors[k % 5],
                   marker=markers[k % 5], edgecolors=SURFACE, linewidths=0.6, zorder=5 + k, label=f"Laptop {k + 1}")
    hi = max(num(r["vs_ref_max"]) for r in rows)
    for k, r in enumerate(rows):
        save_pct = num(r["saving_vs_ref_mean"])
        txt = f"{mean[k]:.2f}x" + ("" if abs(save_pct) < 0.005 else f"  ({-save_pct:+.0%})")
        ax.text(max(mean[k], num(r["vs_ref_max"])) + hi * 0.02, k, txt, va="center", fontsize=8, color=INK2)
    ax.axvline(1.0, color=INK2, lw=0.8, ls="--", zorder=2)
    ax.set_yticks(y, [pretty(r["method"]) for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, hi * 1.25)
    ref = pretty(args.reference)
    ax.set_xlabel(f"Compute relative to {ref} on the same laptop (1.0 = same; mean of {len(laptops)} laptops)")
    ax.set_title("Compute cost relative to the original demo", loc="left")
    from matplotlib.patches import Patch
    bars = [Patch(facecolor=FIXED, label="Baseline (fixed stride)"),
            Patch(facecolor=ADAPT, hatch="///", edgecolor=SURFACE, linewidth=0, label="Adaptive"),
            Patch(facecolor=AXIS, label="Motion check")]
    dots, _ = ax.get_legend_handles_labels()
    # matplotlib fills legend columns first: interleave so row 1 = bar colours, row 2 = laptops
    n = max(len(bars), len(dots))
    blank = Patch(visible=False, label=" ")
    order = [h for pair in zip(bars + [blank] * (n - len(bars)), dots + [blank] * (n - len(dots))) for h in pair]
    ax.legend(handles=order, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=n, fontsize=7.5)
    fig.tight_layout()
    save(fig, args.out or "timing_combined.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("tradeoff")
    a.add_argument("results")
    a.add_argument("--highlight", nargs="*", default=[])
    a.add_argument("--pattern", default="ALL", help="clip pattern to plot (default: all clips pooled)")
    a.add_argument("--title", help="figure title, e.g. 'Report set (held out): accuracy vs. compute'")
    b = sub.add_parser("patterns")
    b.add_argument("results")
    b.add_argument("--methods", nargs="+")
    c = sub.add_parser("timeline")
    c.add_argument("run")
    c.add_argument("--start", type=float)
    c.add_argument("--end", type=float)
    c.add_argument("--title", help="replace the clip description at the start of the title")
    d = sub.add_parser("timing")
    d.add_argument("results")
    e = sub.add_parser("pick")
    e.add_argument("results")
    e.add_argument("--reference", default="fixed_stride2")
    e.add_argument("--max-missed", type=int, default=1)
    e.add_argument("--max-extra-latency", type=float, default=0.2)
    g = sub.add_parser("timing-combined")
    g.add_argument("results", nargs="?", default=os.path.join(HERE, "..", "results_timing"),
                   help="timing_combined.csv or the folder holding it")
    g.add_argument("--reference", default="fixed_stride2")
    for s in (a, b, c, d, e, g):
        s.add_argument("--out", help="output file name inside figures/")
    args = p.parse_args()
    {"tradeoff": tradeoff, "patterns": patterns, "timeline": timeline, "timing": timing, "pick": pick,
     "timing-combined": timing_combined}[args.cmd](args)


if __name__ == "__main__":
    main()
