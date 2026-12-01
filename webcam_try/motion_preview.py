"""Live check of the adaptive motion detector. Does not run TSM and writes nothing.

Left panel: the camera frame the detector receives (not mirrored).
Right panel: the 64x48 grayscale image the detector actually subtracts, scaled up
with nearest-neighbor so each detector pixel stays visible.

The bar shows the score, the threshold, and whether this frame counts as motion.
[ and ] nudge the threshold by 0.0005. Q or Esc closes the window.

    python motion_preview.py
    python motion_preview.py --threshold 0.004
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "project_extension", "code")))
from motion import FrameDiffMotion  # noqa: E402

WINDOW_NAME = "Motion detector"
VIEW_W, VIEW_H = 640, 480


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.004, help="score at or above this counts as motion")
    return p.parse_args()


def put(img, text, x, y, scale=0.7):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)


def draw(frame, gray, score, threshold):
    cam = cv2.resize(frame, (VIEW_W, VIEW_H))
    seen = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    seen = cv2.resize(seen, (VIEW_W, VIEW_H), interpolation=cv2.INTER_NEAREST)
    moving = score >= threshold
    color = (0, 180, 0) if moving else (0, 0, 220)
    cv2.rectangle(cam, (0, 0), (VIEW_W - 1, VIEW_H - 1), color, 8)
    cv2.rectangle(seen, (0, 0), (VIEW_W - 1, VIEW_H - 1), color, 8)
    put(cam, "Camera", 12, 32)
    put(seen, f"Grayscale {gray.shape[1]}x{gray.shape[0]}", 12, 32)

    bar = np.full((72, VIEW_W * 2, 3), 32, dtype=np.uint8)
    state = "MOTION" if moving else "STILL"
    put(bar, state, 16, 46, 1.0)
    put(bar, f"score {score:.4f}    threshold {threshold:.4f}", 220, 46, 0.8)
    return np.vstack((np.hstack((cam, seen)), bar))


def main():
    args = parse_args()
    threshold = args.threshold
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Grant Camera access to this app, then run again.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    detector = FrameDiffMotion()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, VIEW_W * 2, VIEW_H + 72)
    print("Left: camera. Right: grayscale the detector uses. [ ] change threshold. Q quits.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            score = detector.score(frame)
            cv2.imshow(WINDOW_NAME, draw(frame, detector.gray, score, threshold))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("]"):
                threshold = round(threshold + 0.0005, 4)
            elif key == ord("["):
                threshold = round(max(0.0, threshold - 0.0005), 4)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
