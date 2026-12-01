"""Fixed-rate baseline for the TSM online gesture demo (PyTorch only, no TVM/CUDA).

Runs the model on every `--stride`-th frame (stride 2 = original demo) from a
webcam or a video file, and logs per-frame results plus a run summary.

Examples:
    # live webcam, original demo settings, with a preview window
    python baseline.py --source 0 --stride 2

    # pre-recorded clip, sweep of fixed rates, no window
    for s in 1 2 3 4; do python baseline.py --source ../clips/x.mp4 --stride $s; done

Outputs go to project_extension/runs/<run-name>/:
    frames.csv    one row per input frame
    summary.json  counts, latency stats, CPU usage, settings
"""
from runner import common_args, run


class FixedStride:
    extra_cols = []

    def __init__(self, stride):
        self.stride = stride
        self.name = f"fixed_stride{stride}"

    def step(self, frame, i):
        return i % self.stride == 0, False, []

    def status(self):
        return f"stride {self.stride}"

    def summary(self):
        return {}


def main():
    p = common_args(__doc__)
    p.add_argument("--stride", type=int, default=2, help="run inference on every Nth frame (2 = original demo)")
    args = p.parse_args()
    run(args, lambda fps: FixedStride(args.stride), f"stride{args.stride}", "TSM baseline")


if __name__ == "__main__":
    main()
