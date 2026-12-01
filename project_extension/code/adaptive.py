"""Motion-aware adaptive frame sampling for the TSM online gesture demo.

Same model, preprocessing and smoothing as baseline.py (no retraining); only
the choice of which frames to run the model on changes.

Every frame gets a cheap motion score: the region the model sees (centre crop)
is converted to grayscale, shrunk to 64x64, and compared with the previous
frame (mean absolute pixel difference, 0-255). Then:

    motion >= --threshold        -> ACTIVE for at least --hold seconds
    ACTIVE                       -> run the model every --active-stride frames
    IDLE                         -> run it every --idle-stride frames (0 = never)

Optional extras (off by default):
    --burst          run the model right away on the frame that switches IDLE->ACTIVE
    --reset-after S  after S seconds with no motion, clear the model's shift
                     buffers and the smoothing history (prediction -> No gesture)

All decisions use frame counts, not wall-clock time, so results on a video
file are identical on every computer. Motion-check time is logged and counted
in total_compute_time_s.

Examples:
    python adaptive.py --source 0                                   # live webcam demo
    python adaptive.py --source ../clips/x.mp4 --threshold 3 --idle-stride 6 --hold 1
    python sweep.py ...                                             # many settings x clips

Outputs go to project_extension/runs/<run-name>/ (frames.csv has extra columns
motion, active, motion_ms), plus summary.json with "method" set to e.g.
adaptive_t3_a1_i6_h1.
"""
import time

import cv2
import numpy as np

from runner import common_args, run
from sweep import method_tag

MOTION_SIZE = 64


def motion_image(frame):
    """Grayscale 64x64 version of the square centre crop the model sees."""
    h, w = frame.shape[:2]
    side = int(min(h, w) * 224 / 256)
    top, left = (h - side) // 2, (w - side) // 2
    g = cv2.cvtColor(frame[top:top + side, left:left + side], cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (MOTION_SIZE, MOTION_SIZE), interpolation=cv2.INTER_AREA).astype(np.int16)


def motion_score(prev, cur):
    return float(np.mean(np.abs(cur - prev))) if prev is not None else 0.0


class MotionPolicy:
    extra_cols = ["motion", "active", "motion_ms"]

    def __init__(self, fps, threshold, active_stride, idle_stride, hold, burst=False, reset_after=0.0):
        self.threshold = threshold
        self.active_stride = active_stride
        self.idle_stride = idle_stride
        self.hold_frames = round(hold * fps)
        self.reset_frames = round(reset_after * fps) if reset_after else 0
        if self.reset_frames and self.reset_frames <= self.hold_frames:
            raise SystemExit("--reset-after must be longer than --hold")
        self.burst = burst
        self.name = method_tag(threshold, active_stride, idle_stride, hold, burst, reset_after)
        self.prev = None
        self.last_motion = -10**9   # frame index of the last frame above threshold
        self.last_inference = -10**9
        self.was_active = False
        self.motion = 0.0
        self.active_frames = 0

    def step(self, frame, i):
        t0 = time.perf_counter()
        cur = motion_image(frame)
        self.motion = motion_score(self.prev, cur)
        self.prev = cur
        motion_ms = (time.perf_counter() - t0) * 1e3

        if self.motion >= self.threshold:
            self.last_motion = i
        active = i - self.last_motion <= self.hold_frames
        since = i - self.last_inference
        if active:
            run = since >= self.active_stride or (self.burst and not self.was_active)
        else:
            run = self.idle_stride > 0 and since >= self.idle_stride
        reset = bool(self.reset_frames) and i - self.last_motion == self.reset_frames
        if run:
            self.last_inference = i
        self.was_active = active
        self.active_frames += active
        return run, reset, [f"{self.motion:.3f}", int(active), f"{motion_ms:.3f}"]

    def status(self):
        return f"{'ACTIVE' if self.was_active else 'idle'} m={self.motion:4.1f}"

    def summary(self):
        return {"adaptive": {"threshold": self.threshold, "active_stride": self.active_stride,
                             "idle_stride": self.idle_stride, "hold_frames": self.hold_frames,
                             "burst": self.burst, "reset_frames": self.reset_frames,
                             "active_frames": self.active_frames}}


def add_policy_args(p):
    p.add_argument("--threshold", type=float, default=3.0, help="motion score that counts as movement (0-255 scale)")
    p.add_argument("--active-stride", type=int, default=1, help="run the model every N frames while ACTIVE")
    p.add_argument("--idle-stride", type=int, default=6, help="run the model every N frames while IDLE (0 = never)")
    p.add_argument("--hold", type=float, default=1.0, help="seconds to stay ACTIVE after the last movement")
    p.add_argument("--burst", action="store_true", help="run the model immediately when switching IDLE->ACTIVE")
    p.add_argument("--reset-after", type=float, default=0.0,
                   help="seconds without movement after which model state is cleared (0 = never)")


def main():
    p = common_args(__doc__)
    add_policy_args(p)
    args = p.parse_args()

    def make(fps):
        return MotionPolicy(fps, args.threshold, args.active_stride, args.idle_stride, args.hold,
                            args.burst, args.reset_after)

    tag = method_tag(args.threshold, args.active_stride, args.idle_stride, args.hold, args.burst, args.reset_after)
    run(args, make, tag, "TSM adaptive")


if __name__ == "__main__":
    main()
