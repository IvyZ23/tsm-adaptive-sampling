"""One bar chart per evaluation metric, strides 1–4 beside adaptive.

Reads ../results/summary.csv (pattern ALL) and writes a PNG per metric into
../results/. Run after evaluate.py:

    python plot_results.py
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.path.join(HERE, "..", "results"))
SUMMARY = os.path.join(RESULTS, "summary.csv")

ORDER = ["fixed_stride1", "fixed_stride2", "fixed_stride3", "fixed_stride4", "adaptive"]
LABELS = ["Stride 1", "Stride 2", "Stride 3", "Stride 4", "Adaptive"]

# column, filename, chart title, y-axis label, value format
METRICS = [
    ("detection_rate", "detection_rate.png", "Recognition accuracy: gestures detected", "Fraction of gestures", "{:.0%}"),
    ("seg_frame_acc", "seg_frame_acc.png", "Recognition accuracy: frames inside the gesture", "Fraction of in-gesture frames", "{:.0%}"),
    ("latency_s_mean", "latency_s.png", "Recognition latency", "Seconds from gesture start to the correct label", "{:.2f}"),
    ("false_pos_per_min", "false_pos_per_min.png", "False gesture starts during background", "Starts per minute of background", "{:.2f}"),
    ("misclass_per_seg", "misclass_per_seg.png", "Wrong gesture starts inside a gesture", "Starts per gesture", "{:.2f}"),
    ("inference_fraction", "inference_fraction.png", "Computational efficiency: frames sent to TSM", "Fraction of frames", "{:.0%}"),
    ("model_time_s", "model_time_s.png", "Computational efficiency: total processing time", "Seconds, motion check included for adaptive", "{:.0f}"),
    ("inference_ms_mean", "inference_ms.png", "Time per TSM call", "Milliseconds", "{:.1f}"),
    ("avg_cpu_percent", "avg_cpu_percent.png", "Resource use: CPU while the run is active", "Percent of one core", "{:.0f}"),
]


def load_all():
    with open(SUMMARY) as f:
        rows = [r for r in csv.DictReader(f) if r["pattern"] == "ALL"]
    by_method = {r["method"]: r for r in rows}
    missing = [m for m in ORDER if m not in by_method]
    if missing:
        raise SystemExit(f"summary.csv is missing ALL rows for: {', '.join(missing)}")
    return [by_method[m] for m in ORDER]


def main():
    rows = load_all()
    os.makedirs(RESULTS, exist_ok=True)
    colors = ["#4c78a8", "#4c78a8", "#4c78a8", "#4c78a8", "#f58518"]
    for column, filename, title, ylabel, fmt in METRICS:
        values = [float(r[column]) for r in rows]
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        bars = ax.bar(LABELS, values, color=colors)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Sampling method")
        ymax = max(values) * 1.18 if max(values) else 1
        ax.set_ylim(0, ymax)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(value),
                    ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        path = os.path.join(RESULTS, filename)
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
