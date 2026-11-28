"""Shared pieces of the TSM online gesture demo, rewritten without TVM.

Reused by baseline.py now and by the adaptive-sampling scripts later, so every
method uses the same model, preprocessing and output smoothing.
"""
import os
import sys
import urllib.request

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "online_demo"))
from mobilenet_v2_tsm import MobileNetV2  # noqa: E402  (pure PyTorch model)

WEIGHTS_URL = "https://hanlab18.mit.edu/projects/tsm/models/mobilenetv2_jester_online.pth.tar"
WEIGHTS_PATH = os.path.join(HERE, "..", "weights", "mobilenetv2_jester_online.pth.tar")

# Shapes of the 10 temporal-shift buffers (same as online_demo/main.py).
SHIFT_BUFFER_SHAPES = [
    (1, 3, 56, 56),
    (1, 4, 28, 28), (1, 4, 28, 28),
    (1, 8, 14, 14), (1, 8, 14, 14), (1, 8, 14, 14),
    (1, 12, 14, 14), (1, 12, 14, 14),
    (1, 20, 7, 7), (1, 20, 7, 7),
]

CATEGORIES = [
    "Doing other things", "Drumming Fingers", "No gesture", "Pulling Hand In",
    "Pulling Two Fingers In", "Pushing Hand Away", "Pushing Two Fingers Away",
    "Rolling Hand Backward", "Rolling Hand Forward", "Shaking Hand",
    "Sliding Two Fingers Down", "Sliding Two Fingers Left",
    "Sliding Two Fingers Right", "Sliding Two Fingers Up", "Stop Sign",
    "Swiping Down", "Swiping Left", "Swiping Right", "Swiping Up",
    "Thumb Down", "Thumb Up", "Turning Hand Clockwise",
    "Turning Hand Counterclockwise", "Zooming In With Full Hand",
    "Zooming In With Two Fingers", "Zooming Out With Full Hand",
    "Zooming Out With Two Fingers",
]

# Classes the demo's smoothing never outputs (Pulling Hand In, Rolling Hand
# Backward/Forward, Turning Hand Clockwise/Counterclockwise).
MASKED_CLASSES = [7, 8, 21, 22, 3]

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def pick_device(name: str) -> torch.device:
    if name == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU")
        name = "cpu"
    return torch.device(name)


def load_model(device: torch.device) -> torch.nn.Module:
    if not os.path.exists(WEIGHTS_PATH):
        os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
        print(f"Downloading pretrained weights to {WEIGHTS_PATH} ...")
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)
    net = MobileNetV2(n_class=27)
    net.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    return net.eval().to(device)


def init_shift_buffers(device: torch.device):
    return [torch.zeros(s, device=device) for s in SHIFT_BUFFER_SHAPES]


def preprocess(frame: np.ndarray, device: torch.device, fix_bgr: bool = False) -> torch.Tensor:
    """Resize short side to 256, center-crop 224, normalize -> (1, 3, 224, 224).

    Matches the original demo's GroupScale(256) + GroupCenterCrop(224) +
    GroupNormalize. Note the original demo passes OpenCV's BGR frame straight
    to PIL as if it were RGB, so by default we keep that channel order to
    reproduce it faithfully. Set fix_bgr=True to convert to real RGB.
    """
    if fix_bgr:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = frame.shape[:2]
    scale = 256 / min(h, w)
    nh, nw = round(h * scale), round(w * scale)
    frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = int(round((nh - 224) / 2.0)), int(round((nw - 224) / 2.0))
    frame = frame[top:top + 224, left:left + 224]
    x = (frame.astype(np.float32) / 255.0 - _MEAN) / _STD
    x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)
    return x.to(device)


class OutputSmoother:
    """The demo's post-processing: average the last 12 logits, then apply
    process_output() (mask illegal classes, merge 'no action', require two
    consistent predictions before switching)."""

    def __init__(self, history_logit_len: int = 12, refine: bool = True):
        self.history_logit_len = history_logit_len
        self.refine = refine
        self.history_logit = []
        self.history = [2]

    def update(self, logits: np.ndarray) -> int:
        self.history_logit.append(logits)
        self.history_logit = self.history_logit[-self.history_logit_len:]
        idx_ = int(np.argmax(sum(self.history_logit), axis=1)[0])
        if not self.refine:
            return idx_
        if idx_ in MASKED_CLASSES:  # mask out illegal actions
            idx_ = self.history[-1]
        if idx_ == 0:  # use only a single "no action" class
            idx_ = 2
        if idx_ != self.history[-1] and len(self.history) >= 2:
            if self.history[-1] != self.history[-2]:
                idx_ = self.history[-1]
        self.history.append(idx_)
        self.history = self.history[-20:]
        return self.history[-1]
