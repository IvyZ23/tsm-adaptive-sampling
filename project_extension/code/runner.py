"""Frame loop shared by baseline.py and adaptive.py.

Both scripts run exactly the same code (model, preprocessing, smoothing,
logging, timing); they differ only in the *policy* that decides, frame by
frame, whether to run the model. A policy has:

    name                      method name written to summary.json
    extra_cols                extra per-frame columns for frames.csv
    step(frame, i) -> (run_inference, reset_state, extra_values)
    status()                  short text for the preview window
    summary()                 extra fields for summary.json
"""
import argparse
import csv
import json
import os
import time
from datetime import datetime

import cv2
import numpy as np
import psutil
import torch

from tsm_common import (CATEGORIES, HERE, OutputSmoother, init_shift_buffers,
                        load_model, pick_device, preprocess)

NO_GESTURE = 2


def common_args(description):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="webcam index (e.g. 0) or path to a video file")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"], help="cpu (default, most stable timings) or mps (Apple GPU)")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads; fix this for comparable runs")
    p.add_argument("--fix-bgr", action="store_true", help="feed true RGB to the model (original demo feeds BGR)")
    p.add_argument("--max-frames", type=int, default=None, help="stop after this many frames")
    p.add_argument("--display", dest="display", action="store_true", default=None, help="show preview window")
    p.add_argument("--no-display", dest="display", action="store_false", help="no preview window")
    p.add_argument("--run-name", default=None, help="output folder name (default: auto)")
    p.add_argument("--out-dir", default=os.path.join(HERE, "..", "runs"))
    return p


def open_source(source: str):
    is_webcam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_webcam else source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source {source!r}" +
                         (" (on macOS, grant camera access to your terminal/VS Code)" if is_webcam else ""))
    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    return cap, is_webcam, fps


def draw(frame, label, infer_fps, status, mirror, ran):
    img = cv2.resize(frame, (640, 480))
    if mirror:
        img = img[:, ::-1].copy()
    if ran:  # small dot when the model ran on this frame
        cv2.circle(img, (620, 20), 8, (0, 0, 255), -1)
    bar = np.full((48, 640, 3), 255, dtype=np.uint8)
    cv2.putText(bar, f"Prediction: {label}", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(bar, status, (400, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return np.concatenate((img, bar), axis=0)


def stats(a):
    if not len(a):
        return {"mean": None, "p50": None, "p95": None}
    return {"mean": float(np.mean(a)), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95))}


def run(args, make_policy, run_tag, window_name):
    """make_policy(fps) -> policy. run_tag goes into the default run name."""
    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    cap, is_webcam, src_fps = open_source(args.source)
    if not is_webcam:
        args.source = os.path.abspath(args.source)  # so evaluate.py can find the clip's labels
    display = is_webcam if args.display is None else args.display
    policy = make_policy(src_fps if src_fps > 1 else 30.0)

    src_tag = "webcam" if is_webcam else os.path.splitext(os.path.basename(args.source))[0]
    run_name = args.run_name or f"{src_tag}_{run_tag}_{device.type}_{datetime.now():%Y%m%d-%H%M%S}"
    out_dir = os.path.abspath(os.path.join(args.out_dir, run_name))
    os.makedirs(out_dir, exist_ok=True)

    net = load_model(device)
    buffers = init_shift_buffers(device)
    smoother = OutputSmoother()

    # Warm up so the first real frame's latency isn't dominated by one-off setup.
    with torch.no_grad():
        dummy = init_shift_buffers(device)
        for _ in range(5):
            out = net(torch.zeros(1, 3, 224, 224, device=device), *dummy)
            out[0].cpu()

    if display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    proc = psutil.Process()
    proc.cpu_percent(None)  # prime the counter
    cpu_t0 = sum(proc.cpu_times()[:2])
    wall_t0 = time.perf_counter()

    csv_f = open(os.path.join(out_dir, "frames.csv"), "w", newline="")
    writer = csv.writer(csv_f)
    writer.writerow(["frame_idx", "t_video_s", "t_wall_s", "ran_inference", "preprocess_ms",
                     "inference_ms", "raw_pred", "smoothed_pred", "smoothed_label"] + list(policy.extra_cols))

    pred = NO_GESTURE  # "No gesture" until the first inference
    raw_pred = ""
    pre_times, inf_times, policy_times = [], [], []
    cpu_samples = []
    last_cpu_sample = wall_t0
    infer_fps = 0.0
    n_frames = n_resets = 0
    interrupted = False

    print(f"Running: source={args.source} method={policy.name} device={device} -> {out_dir}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i = n_frames
            n_frames += 1
            t_wall = time.perf_counter() - wall_t0
            t_video = i / src_fps if (src_fps and not is_webcam) else t_wall

            t0 = time.perf_counter()
            ran, reset, extras = policy.step(frame, i)
            policy_times.append((time.perf_counter() - t0) * 1e3)
            if reset:
                buffers = init_shift_buffers(device)
                smoother = OutputSmoother()
                pred = NO_GESTURE
                n_resets += 1

            pre_ms = inf_ms = ""
            if ran:
                t1 = time.perf_counter()
                x = preprocess(frame, device, fix_bgr=args.fix_bgr)
                t2 = time.perf_counter()
                with torch.no_grad():
                    out = net(x, *buffers)
                logits = out[0].cpu().numpy()  # .cpu() also synchronizes MPS
                buffers = list(out[1:])
                t3 = time.perf_counter()
                raw_pred = int(np.argmax(logits, axis=1)[0])
                pred = smoother.update(logits)
                pre_ms, inf_ms = (t2 - t1) * 1e3, (t3 - t2) * 1e3
                pre_times.append(pre_ms)
                inf_times.append(inf_ms)
                infer_fps = 1000.0 / (pre_ms + inf_ms)

            writer.writerow([i, f"{t_video:.4f}", f"{t_wall:.4f}", int(ran),
                             f"{pre_ms:.3f}" if ran else "", f"{inf_ms:.3f}" if ran else "",
                             raw_pred, pred, CATEGORIES[pred]] + list(extras))

            now = time.perf_counter()
            if now - last_cpu_sample >= 0.5:
                cpu_samples.append(proc.cpu_percent(None))
                last_cpu_sample = now

            if display:
                status = f"{infer_fps:4.0f} inf/s  {policy.status()}"
                cv2.imshow(window_name, draw(frame, CATEGORIES[pred], infer_fps, status, is_webcam, ran))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            if args.max_frames and n_frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        interrupted = True
    finally:
        wall = time.perf_counter() - wall_t0
        cpu = sum(proc.cpu_times()[:2]) - cpu_t0
        csv_f.close()
        cap.release()
        if display:
            cv2.destroyAllWindows()

    if interrupted and not is_webcam:
        # A partial run on a clip must not look finished (sweep/timing skip runs
        # that have summary.json), so don't write one.
        raise SystemExit(f"Interrupted after {n_frames} frames; no summary written for {out_dir}")
    n_inf = len(inf_times)
    model_s = (sum(pre_times) + sum(inf_times)) / 1e3
    policy_s = sum(policy_times) / 1e3
    summary = {
        "settings": {**vars(args), "method": policy.name, "device": str(device),
                     "torch_threads": torch.get_num_threads(), "source_fps": src_fps,
                     "torch_version": torch.__version__},
        "frames": n_frames,
        "inference_calls": n_inf,
        "inference_fraction": n_inf / n_frames if n_frames else None,
        "resets": n_resets,
        "wall_time_s": wall,
        "total_model_time_s": model_s,       # preprocess + model, frames that ran only
        "total_policy_time_s": policy_s,     # deciding which frames to run (motion check)
        "total_compute_time_s": model_s + policy_s,
        "preprocess_ms": stats(pre_times),
        "inference_ms": stats(inf_times),
        "policy_ms": stats(policy_times),
        "process_cpu_time_s": cpu,
        "avg_cpu_percent": 100.0 * cpu / wall if wall else None,  # 100% = one full core
        "cpu_percent_samples": cpu_samples,
        "peak_rss_mb": proc.memory_info().rss / 2**20,
        **policy.summary(),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{n_frames} frames, {n_inf} inference calls ({summary['inference_fraction']:.0%}) in {wall:.1f}s")
    if n_inf:
        print(f"inference: mean {summary['inference_ms']['mean']:.2f} ms, p95 {summary['inference_ms']['p95']:.2f} ms; "
              f"policy: mean {summary['policy_ms']['mean']:.3f} ms/frame")
    print(f"avg CPU {summary['avg_cpu_percent']:.0f}% of one core; results in {out_dir}")
    return out_dir
