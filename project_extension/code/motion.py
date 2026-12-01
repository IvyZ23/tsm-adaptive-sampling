"""Cheap motion score for adaptive TSM sampling.

Downsampled grayscale frame difference, the method named in the project proposal.
A 64x48 absolute difference is enough to separate a gesture from a still pause and
costs well under a millisecond, against ~29 ms for one TSM call.

Score is the mean absolute pixel change divided by 255, so it lies in [0, 1].
"""
import cv2
import numpy as np


class FrameDiffMotion:
    """Successive-frame difference on a small grayscale image.

    The previous gray frame is kept and compared in place. Call reset() at the
    start of a new clip. The first frame returns 0 because there is no pair yet.
    """

    def __init__(self, width: int = 64, height: int = 48):
        self.width = width
        self.height = height
        self._prev = None
        self.gray = None

    def reset(self):
        self._prev = None
        self.gray = None

    def score(self, frame_bgr: np.ndarray) -> float:
        small = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.gray = gray
        if self._prev is None:
            self._prev = gray
            return 0.0
        value = float(cv2.mean(cv2.absdiff(gray, self._prev))[0]) / 255.0
        self._prev = gray
        return value
