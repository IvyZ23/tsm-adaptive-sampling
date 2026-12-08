"""Split-screen live demo: the original TSM gesture demo vs motion-gated sampling.

Every frame is fed to two lanes that share one network but keep separate
temporal-shift buffers and output smoothing:

    left   ORIGINAL   fixed stride 2 (model on every 2nd frame, as in online_demo)
    right  ADAPTIVE   motion gate, final settings t1.5 a2 i8 h1 by default

The bottom panel shows the running compute saving (model + motion-check time
measured on this machine), how often the two lanes show the same prediction,
the motion score against the threshold, and tick strips of which frames each
lane ran the model on.

Keys:   q / Esc quit    r reset counters    space pause    t show/hide threshold slider

Examples:
    python demo_split.py                                      # webcam 0
    python demo_split.py --source ../clips/ivy_busy_20261129-115458.mp4 --loop
    python demo_split.py --source ../clips/a.mp4 ../clips/b.mp4 ../clips/c.mp4 --loop   # play in order, repeat
    python demo_split.py --source ../clips/x.mp4 --no-display --save ../demo.mp4   # render a backup video

Nothing is written to runs/; this script is for showing, not for measuring.
Compute times here include running both lanes on one CPU, so quote the
poster's numbers (timing.py) rather than this screen's.
"""
import argparse
import collections
import os
import time

import cv2
import numpy as np
import torch

from adaptive import MotionPolicy
from baseline import FixedStride
from runner import NO_GESTURE, open_source
from tsm_common import CATEGORIES, OutputSmoother, init_shift_buffers, load_model, pick_device, preprocess

HISTORY = 150          # frames shown in the motion and tick strips (~5 s at 30 fps)
PANEL_W, PANEL_H = 480, 360
W = 2 * PANEL_W
WINDOW = "TSM: original vs adaptive frame sampling"
FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR colours
WHITE, BLACK, GREY, LIGHT = (255, 255, 255), (30, 30, 30), (130, 130, 130), (225, 225, 225)
BLUE, ORANGE, GREEN, RED = (180, 110, 40), (40, 140, 240), (70, 160, 60), (50, 50, 220)


class Lane:
    """One policy with its own model state, prediction and counters."""

    def __init__(self, title, colour, policy, device):
        self.title, self.colour, self.policy, self.device = title, colour, policy, device
        self.reset_state()
        self.reset_counters()

    def reset_state(self):
        self.buffers = init_shift_buffers(self.device)
        self.smoother = OutputSmoother()
        self.pred = NO_GESTURE

    def reset_counters(self):
        self.runs = 0
        self.compute_ms = 0.0
        self.ran_hist = collections.deque(maxlen=HISTORY)

    def decide(self, frame, i):
        t0 = time.perf_counter()
        ran, reset, _ = self.policy.step(frame, i)
        self.compute_ms += (time.perf_counter() - t0) * 1e3
        if reset:
            self.reset_state()
        self.ran_hist.append(ran)
        return ran

    def infer(self, net, x, pre_ms):
        t0 = time.perf_counter()
        with torch.no_grad():
            out = net(x, *self.buffers)
        logits = out[0].cpu().numpy()  # .cpu() also synchronizes MPS
        self.buffers = list(out[1:])
        self.pred = self.smoother.update(logits)
        self.compute_ms += pre_ms + (time.perf_counter() - t0) * 1e3
        self.runs += 1


def text(img, s, org, scale=0.6, colour=BLACK, thick=1):
    cv2.putText(img, s, org, FONT, scale, colour, thick, cv2.LINE_AA)


def text_right(img, s, right, y, scale=0.6, colour=BLACK, thick=1):
    (tw, _), _ = cv2.getTextSize(s, FONT, scale, thick)
    text(img, s, (right - tw, y), scale, colour, thick)


def draw_panel(frame, lane, mirror, ran, subtitle, chip=None):
    """Header + video + prediction bar for one lane."""
    head = np.full((44, PANEL_W, 3), 255, np.uint8)
    cv2.rectangle(head, (0, 0), (PANEL_W, 5), lane.colour, -1)
    text(head, lane.title, (12, 32), 0.75, lane.colour, 2)
    text(head, subtitle, (150, 31), 0.48, GREY)
    if chip:
        label, colour = chip
        (tw, _), _ = cv2.getTextSize(label, FONT, 0.55, 2)
        cv2.rectangle(head, (PANEL_W - tw - 26, 12), (PANEL_W - 8, 38), colour, -1)
        text(head, label, (PANEL_W - tw - 17, 31), 0.55, WHITE, 2)

    img = cv2.resize(frame, (PANEL_W, PANEL_H))
    if mirror:
        img = img[:, ::-1].copy()
    if ran:  # red dot on frames where this lane ran the model
        cv2.circle(img, (PANEL_W - 18, 18), 9, RED, -1)

    bar = np.full((64, PANEL_W, 3), 255, np.uint8)
    label = CATEGORIES[lane.pred]
    text(bar, label, (12, 30), 0.8, GREY if lane.pred == NO_GESTURE else BLACK, 2)
    text(bar, "model runs", (12, 54), 0.5, GREY)
    text(bar, f"{lane.runs:,}", (110, 55), 0.6, lane.colour, 2)
    return np.concatenate((head, img, bar), axis=0)


def draw_bottom(orig, adap, policy, motion_hist, agree, seen, loop_fps, paused, clip_label=""):
    h = 250
    img = np.full((h, W, 3), 248, np.uint8)
    cv2.line(img, (0, 0), (W, 0), LIGHT, 2)

    # Row 1: headline numbers
    if orig.runs >= 10 and orig.compute_ms > 0:
        saved = 1 - adap.compute_ms / orig.compute_ms
        text(img, f"{saved:.0%}", (16, 62), 1.7, GREEN if saved >= 0 else RED, 4)
    else:
        text(img, "--", (16, 62), 1.7, GREY, 4)
    text(img, "less compute than the original", (150, 38), 0.6, BLACK, 1)
    text(img, "(model + motion-check time, this session)", (150, 60), 0.45, GREY)
    if seen:
        text_right(img, f"same prediction on {agree / seen:.0%} of frames", W - 16, 38, 0.6)
    text_right(img, (clip_label + "   " if clip_label else "") + f"{loop_fps:4.1f} fps" +
               ("   PAUSED" if paused else ""), W - 16, 60, 0.45, GREY)

    # Row 2: motion score vs threshold
    x0, x1, y_top, y_bot = 100, W - 16, 88, 168
    cw = (x1 - x0) / HISTORY
    text(img, "motion", (16, 122), 0.5, BLACK)
    text(img, "score", (16, 140), 0.5, BLACK)
    cv2.rectangle(img, (x0, y_top), (x1, y_bot), WHITE, -1)
    top = max(4 * policy.threshold, 8.0)
    for k, (m, active) in enumerate(motion_hist):
        bh = int(min(m / top, 1.0) * (y_bot - y_top))
        xa = int(x0 + k * cw)
        cv2.rectangle(img, (xa, y_bot - bh), (int(xa + cw) - 1, y_bot), ORANGE if active else LIGHT, -1)
    ty = int(y_bot - policy.threshold / top * (y_bot - y_top))
    for xa in range(x0, x1, 12):  # dashed threshold line
        cv2.line(img, (xa, ty), (min(xa + 6, x1), ty), RED, 1)
    text_right(img, f"threshold {policy.threshold:g}", x1 - 4, ty - 5, 0.42, RED)

    # Row 3: which frames each lane ran the model on
    for row, lane in enumerate((orig, adap)):
        y = 186 + row * 30
        text(img, "original" if lane is orig else "adaptive", (16, y + 16), 0.5, lane.colour)
        for k, ran in enumerate(lane.ran_hist):
            xa = int(x0 + k * cw)
            cv2.rectangle(img, (xa, y), (max(int(xa + cw) - 2, xa), y + 20), lane.colour if ran else LIGHT, -1)
    text_right(img, "<- older    each tick = one frame, filled = model ran    now ->", x1, h - 6, 0.4, GREY)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", nargs="+", default=["0"],
                   help="webcam index (e.g. 0), or one or more video files played in order")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--fix-bgr", action="store_true", help="feed true RGB to the model (original demo feeds BGR)")
    p.add_argument("--stride", type=int, default=2, help="original lane's fixed stride (2 = original demo)")
    p.add_argument("--threshold", type=float, default=1.5)
    p.add_argument("--active-stride", type=int, default=2)
    p.add_argument("--idle-stride", type=int, default=8)
    p.add_argument("--hold", type=float, default=1.0)
    p.add_argument("--loop", action="store_true", help="after the last video file, start again from the first")
    p.add_argument("--no-display", dest="display", action="store_false", help="no window (use with --save)")
    p.add_argument("--save", default=None, help="also write the rendered demo to this .mp4")
    p.add_argument("--max-frames", type=int, default=None)
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    sources = args.source
    if len(sources) > 1 and any(s.isdigit() for s in sources):
        raise SystemExit("Give either one webcam index or a list of video files, not both")
    src_idx = 0
    cap, is_webcam, src_fps = open_source(sources[0])
    fps = src_fps if src_fps > 1 else 30.0

    def clip_label():
        if is_webcam:
            return ""
        name = os.path.splitext(os.path.basename(sources[src_idx]))[0]
        return f"clip {src_idx + 1}/{len(sources)}: {name}" if len(sources) > 1 else name

    net = load_model(device)
    with torch.no_grad():  # warm-up
        dummy = init_shift_buffers(device)
        for _ in range(5):
            net(torch.zeros(1, 3, 224, 224, device=device), *dummy)[0].cpu()

    policy = MotionPolicy(fps, args.threshold, args.active_stride, args.idle_stride, args.hold)
    orig = Lane("ORIGINAL", BLUE, FixedStride(args.stride), device)
    adap = Lane("ADAPTIVE", ORANGE, policy, device)
    orig_sub = f"model every {args.stride}{'nd' if args.stride == 2 else 'th'} frame"
    adap_sub = f"every {args.active_stride} moving / {args.idle_stride} still"
    motion_hist = collections.deque(maxlen=HISTORY)
    agree = seen = 0

    show_slider = False
    if args.display:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    def set_threshold(v):
        policy.threshold = max(v, 1) / 10.0

    writer = None
    i = 0
    paused = False
    canvas = None
    loop_fps, t_last = 0.0, time.perf_counter()
    pace_t0, pace_i0 = time.perf_counter(), 0   # file playback runs at the clip's frame rate
    print(f"Demo: source={' '.join(sources)} device={device}. Keys: q quit, r reset, space pause, t slider")
    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    if is_webcam:
                        break
                    nxt = src_idx + 1
                    if nxt == len(sources):
                        if not args.loop:
                            break
                        nxt = 0
                    # Next clip (or the same one again): fresh model state on both
                    # sides, and the cut between clips doesn't count as motion.
                    cap.release()
                    cap, _, src_fps = open_source(sources[nxt])
                    src_idx = nxt
                    fps = src_fps if src_fps > 1 else 30.0
                    for lane in (orig, adap):
                        lane.reset_state()
                    policy.prev = None
                    pace_t0, pace_i0 = time.perf_counter(), i
                    continue
                ran = [orig.decide(frame, i), adap.decide(frame, i)]
                if any(ran):
                    t0 = time.perf_counter()
                    x = preprocess(frame, device, fix_bgr=args.fix_bgr)
                    pre_ms = (time.perf_counter() - t0) * 1e3
                    for lane, r in zip((orig, adap), ran):
                        if r:
                            lane.infer(net, x, pre_ms)
                motion_hist.append((policy.motion, policy.was_active))
                seen += 1
                agree += orig.pred == adap.pred

                now = time.perf_counter()
                loop_fps = 0.9 * loop_fps + 0.1 / max(now - t_last, 1e-6) if loop_fps else 1 / max(now - t_last, 1e-6)
                t_last = now

                chip = ("ACTIVE", GREEN) if policy.was_active else ("IDLE", GREY)
                top = np.concatenate((draw_panel(frame, orig, is_webcam, ran[0], orig_sub),
                                      draw_panel(frame, adap, is_webcam, ran[1], adap_sub, chip)), axis=1)
                cv2.line(top, (PANEL_W, 0), (PANEL_W, top.shape[0]), LIGHT, 2)
                canvas = np.concatenate((top, draw_bottom(orig, adap, policy, motion_hist, agree, seen,
                                                          loop_fps, paused, clip_label())), axis=0)
                if args.save:
                    if writer is None:
                        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                                 (canvas.shape[1], canvas.shape[0]))
                    writer.write(canvas)
                i += 1
                if args.max_frames and i >= args.max_frames:
                    break

            if not args.display:
                continue
            cv2.imshow(WINDOW, canvas)
            # Play files at their own frame rate; the webcam paces itself.
            wait = 1
            if not is_webcam and not paused:
                wait = max(1, int((pace_t0 + (i - pace_i0) / fps - time.perf_counter()) * 1000))
            key = cv2.waitKey(wait if not paused else 30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                orig.reset_counters()
                adap.reset_counters()
                motion_hist.clear()
                agree = seen = 0
            if key == ord(" "):
                paused = not paused
                if not paused:  # don't count the pause against file playback pacing
                    pace_t0, pace_i0 = time.perf_counter(), i
            if key == ord("t") and not show_slider:
                cv2.createTrackbar("threshold x10", WINDOW, int(round(policy.threshold * 10)), 80, set_threshold)
                show_slider = True
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.display:
            cv2.destroyAllWindows()

    if orig.compute_ms:
        print(f"{i} frames. Model runs: original {orig.runs}, adaptive {adap.runs} "
              f"({adap.runs / max(orig.runs, 1):.0%}). Compute saved {1 - adap.compute_ms / orig.compute_ms:.0%}. "
              f"Same prediction on {agree / max(seen, 1):.0%} of frames.")
    if args.save:
        print(f"Saved {args.save}")


if __name__ == "__main__":
    main()
