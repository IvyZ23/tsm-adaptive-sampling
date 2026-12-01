"""Adaptive-stride TSM. Same logs as baseline.py, so evaluate.py can compare them.

Motion comes from motion.FrameDiffMotion. While the score stays above
--motion-threshold, and for --hold seconds after it last did, TSM runs at
--fast-stride (2 = the original demo). Otherwise it runs at --slow-stride.
Crossing the threshold runs the model on that frame immediately, so a gesture
does not wait for the next slow slot.

Writes project_extension/runs/<run-name>/frames.csv and summary.json.
summary.json sets settings.method to "adaptive". total_model_time_s includes
preprocess, inference, and the motion check.

Examples:
    python adaptive.py --source ../clips/some_clip.mp4 --no-display
    python adaptive.py --source 0                  # live window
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

from motion import FrameDiffMotion
from tsm_common import (CATEGORIES, OutputSmoother, init_shift_buffers, load_model,
                        pick_device, preprocess)

WINDOW_NAME = "TSM adaptive"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="webcam index or path to a video file")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads; fix this for comparable runs")
    p.add_argument("--fix-bgr", action="store_true", help="feed true RGB to the model (original demo feeds BGR)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--display", dest="display", action="store_true", default=None)
    p.add_argument("--no-display", dest="display", action="store_false")
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "runs"))
    p.add_argument("--motion-threshold", type=float, default=0.004,
                   help="mean abs difference / 255 that counts as motion (measured on these clips)")
    p.add_argument("--fast-stride", type=int, default=2, help="stride while motion is present (2 = original demo)")
    p.add_argument("--slow-stride", type=int, default=8, help="stride while the scene is still")
    p.add_argument("--hold", type=float, default=0.8, help="seconds to keep the fast stride after motion drops")
    p.add_argument("--method", default="adaptive")
    return p.parse_args()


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


def _put(img, text, x, y, scale=0.7, color=(255, 255, 255)):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def draw(frame, gray, label, stride, motion, threshold, ran, inf_ms, fast_stride):
    """Mirrored preview. The grayscale inset is the 64x48 image the detector subtracts."""
    img = cv2.resize(frame, (640, 480))
    img = img[:, ::-1].copy()
    moving = motion >= threshold
    border = (0, 180, 0) if moving else (0, 0, 220)
    cv2.rectangle(img, (0, 0), (639, 479), border, 8)
    if gray is not None:
        thumb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        thumb = cv2.resize(thumb, (192, 144), interpolation=cv2.INTER_NEAREST)
        thumb = thumb[:, ::-1].copy()
        img[16:160, 432:624] = thumb
        cv2.rectangle(img, (432, 16), (624, 160), (255, 255, 255), 1)
        _put(img, "detector", 440, 154, 0.45)
    _put(img, label, 16, 44, 0.9)
    _put(img, "MOTION" if moving else "STILL", 16, 84, 0.8, (180, 255, 180) if moving else (180, 180, 255))

    bar = np.full((64, 640, 3), 32, dtype=np.uint8)
    rate = "fast" if stride <= fast_stride else "idle"
    inf = f"{inf_ms:.0f} ms" if inf_ms != "" else "skipped"
    _put(bar, f"score {motion:.4f}   threshold {threshold:.4f}", 12, 26, 0.55)
    _put(bar, f"stride {stride} ({rate})   this frame: {inf}", 12, 52, 0.55)
    return np.concatenate((img, bar), axis=0)


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def main():
    args = parse_args()
    if args.fast_stride < 1 or args.slow_stride < 1:
        raise SystemExit("strides must be >= 1")
    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    cap, is_webcam, src_fps = open_source(args.source)
    if not is_webcam:
        args.source = os.path.abspath(args.source)
    display = is_webcam if args.display is None else args.display
    fps_for_hold = src_fps if (src_fps and not is_webcam) else 30.0
    hold_frames = max(1, int(round(args.hold * fps_for_hold)))

    src_tag = "webcam" if is_webcam else os.path.splitext(os.path.basename(args.source))[0]
    run_name = args.run_name or f"{src_tag}_{args.method}_{device.type}_{datetime.now():%Y%m%d-%H%M%S}"
    out_dir = os.path.abspath(os.path.join(args.out_dir, run_name))
    os.makedirs(out_dir, exist_ok=True)

    net = load_model(device)
    buffers = init_shift_buffers(device)
    smoother = OutputSmoother()
    motion_det = FrameDiffMotion()

    with torch.no_grad():
        dummy = init_shift_buffers(device)
        for _ in range(5):
            out = net(torch.zeros(1, 3, 224, 224, device=device), *dummy)
            out[0].cpu()

    if display:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    proc = psutil.Process()
    proc.cpu_percent(None)
    cpu_t0 = sum(proc.cpu_times()[:2])
    wall_t0 = time.perf_counter()

    csv_f = open(os.path.join(out_dir, "frames.csv"), "w", newline="")
    writer = csv.writer(csv_f)
    writer.writerow(["frame_idx", "t_video_s", "t_wall_s", "ran_inference", "preprocess_ms",
                     "inference_ms", "motion", "stride", "raw_pred", "smoothed_pred", "smoothed_label"])

    pred = 2
    raw_pred = ""
    last_inf_ms = ""
    pre_times, inf_times, motion_times = [], [], []
    cpu_samples = []
    last_cpu_sample = wall_t0
    stride = args.slow_stride
    last_infer = -10**9
    hold_until = -1
    n_frames = 0

    print(f"Running: source={args.source} method={args.method} fast={args.fast_stride} "
          f"slow={args.slow_stride} threshold={args.motion_threshold} device={device} -> {out_dir}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i = n_frames
            n_frames += 1
            t_wall = time.perf_counter() - wall_t0
            t_video = i / src_fps if (src_fps and not is_webcam) else t_wall

            t_m0 = time.perf_counter()
            motion = motion_det.score(frame)
            motion_times.append((time.perf_counter() - t_m0) * 1e3)

            if motion >= args.motion_threshold:
                hold_until = i + hold_frames
            stride = args.fast_stride if i <= hold_until else args.slow_stride
            # A rising edge runs now, so the gesture is not postponed to the next slow slot.
            due = (i - last_infer) >= stride
            wake = motion >= args.motion_threshold and (i - last_infer) >= args.fast_stride
            ran = due or wake

            pre_ms = inf_ms = ""
            if ran:
                t1 = time.perf_counter()
                x = preprocess(frame, device, fix_bgr=args.fix_bgr)
                t2 = time.perf_counter()
                with torch.no_grad():
                    out = net(x, *buffers)
                logits = out[0].cpu().numpy()
                buffers = list(out[1:])
                t3 = time.perf_counter()
                raw_pred = int(np.argmax(logits, axis=1)[0])
                pred = smoother.update(logits)
                pre_ms, inf_ms = (t2 - t1) * 1e3, (t3 - t2) * 1e3
                pre_times.append(pre_ms)
                inf_times.append(inf_ms)
                last_inf_ms = inf_ms
                last_infer = i

            writer.writerow([i, f"{t_video:.4f}", f"{t_wall:.4f}", int(ran),
                             f"{pre_ms:.3f}" if ran else "", f"{inf_ms:.3f}" if ran else "",
                             f"{motion:.5f}", stride, raw_pred, pred, CATEGORIES[pred]])

            now = time.perf_counter()
            if now - last_cpu_sample >= 0.5:
                cpu_samples.append(proc.cpu_percent(None))
                last_cpu_sample = now

            if display:
                shown = last_inf_ms if ran else ""
                cv2.imshow(WINDOW_NAME, draw(frame, motion_det.gray, CATEGORIES[pred], stride, motion,
                                             args.motion_threshold, ran, shown, args.fast_stride))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            if args.max_frames and n_frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        wall = time.perf_counter() - wall_t0
        cpu = sum(proc.cpu_times()[:2]) - cpu_t0
        csv_f.close()
        cap.release()
        if display:
            cv2.destroyAllWindows()

    n_inf = len(inf_times)
    proc_ms = [p + q for p, q in zip(pre_times, inf_times)]
    summary = {
        "settings": {**vars(args), "device": str(device), "torch_threads": torch.get_num_threads(),
                     "source_fps": src_fps, "torch_version": torch.__version__,
                     "hold_frames": hold_frames},
        "frames": n_frames,
        "inference_calls": n_inf,
        "inference_fraction": n_inf / n_frames if n_frames else None,
        "wall_time_s": wall,
        "total_model_time_s": (sum(proc_ms) + sum(motion_times)) / 1e3,
        "tsm_time_s": sum(proc_ms) / 1e3,
        "motion_time_s": sum(motion_times) / 1e3,
        "preprocess_ms": {"mean": float(np.mean(pre_times)) if n_inf else None, "p50": pct(pre_times, 50), "p95": pct(pre_times, 95)},
        "inference_ms": {"mean": float(np.mean(inf_times)) if n_inf else None, "p50": pct(inf_times, 50), "p95": pct(inf_times, 95)},
        "motion_ms": {"mean": float(np.mean(motion_times)) if motion_times else None,
                      "p50": pct(motion_times, 50), "p95": pct(motion_times, 95)},
        "process_cpu_time_s": cpu,
        "avg_cpu_percent": 100.0 * cpu / wall if wall else None,
        "cpu_percent_samples": cpu_samples,
        "peak_rss_mb": proc.memory_info().rss / 2**20,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{n_frames} frames, {n_inf} inference calls ({summary['inference_fraction']:.2%} of frames) in {wall:.1f}s")
    if n_inf:
        print(f"inference: mean {summary['inference_ms']['mean']:.2f} ms; "
              f"motion check: mean {summary['motion_ms']['mean']:.3f} ms "
              f"(total {summary['motion_time_s']:.2f}s)")
    print(f"avg CPU {summary['avg_cpu_percent']:.0f}% of one core; results in {out_dir}")


if __name__ == "__main__":
    main()
