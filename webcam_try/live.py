"""Live webcam preview of the TSM Jester demo. Writes nothing to disk.

Same model, preprocessing, smoothing, and stride as online_demo/main.py
(inference on every other frame). PyTorch instead of TVM, so it runs on a laptop.

    python live.py
    python live.py --stride 1 --device mps

Q or Esc closes the window.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "project_extension", "code")))
from tsm_common import (CATEGORIES, OutputSmoother, init_shift_buffers, load_model,  # noqa: E402
                        pick_device, preprocess)

WINDOW_NAME = "Video Gesture Recognition"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--stride", type=int, default=2, help="run the model every Nth frame (2 = original demo)")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    return p.parse_args()


def draw(frame, label, infer_fps):
    img = cv2.resize(frame, (640, 480))
    img = img[:, ::-1].copy()
    bar = np.full((48, 640, 3), 255, dtype=np.uint8)
    cv2.putText(bar, f"Prediction: {label}", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(bar, f"{infer_fps:5.1f} Vid/s", (470, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return np.concatenate((img, bar), axis=0)


def main():
    args = parse_args()
    device = pick_device(args.device)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Grant Camera access to this app, then run again.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

    net = load_model(device)
    buffers = init_shift_buffers(device)
    smoother = OutputSmoother()
    with torch.no_grad():
        dummy = init_shift_buffers(device)
        for _ in range(3):
            out = net(torch.zeros(1, 3, 224, 224, device=device), *dummy)
            out[0].cpu()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 640, 528)
    label, infer_fps = "No gesture", 0.0
    i = 0
    print(f"Camera open on {device}, stride {args.stride}. Q or Esc to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % args.stride == 0:
                t1 = time.perf_counter()
                with torch.no_grad():
                    out = net(preprocess(frame, device), *buffers)
                logits = out[0].cpu().numpy()
                buffers = list(out[1:])
                label = CATEGORIES[smoother.update(logits)]
                infer_fps = 1.0 / max(time.perf_counter() - t1, 1e-6)
            cv2.imshow(WINDOW_NAME, draw(frame, label, infer_fps))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            i += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
